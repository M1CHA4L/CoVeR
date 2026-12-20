"""Offline 4-task CoVeR head ablation & closed-loop real-robot-like visual SAC + CoVeR benchmark."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
import time

import numpy as np
import torch

from cover.envs import TASK_SPECS, make_task_env
from cover.envs.tabletop_envs import expert_action
from cover.online_head_verify import DualSpeedCoVeR, OnlineAuditTrigger, vlm_prior_from_score
from cover.paths import MODEL_PATH as DEFAULT_MODEL
from cover import pixel_sac as px
from cover.usb_perception import USBScorer
from cover.usb_rollouts import EVAL_SEEDS

from experiments.benchmarks.decoupled_core_control import run_decoupled_core_control as core
from experiments.visual_audit.calibrate_prior import validate_calibration

TASKS: tuple[str, ...] = ("place_in_bin", "usb_insertion", "pick_cube", "stack_cube")
REGION_CONFIGS: dict[str, dict] = {
    "usb_insertion": {
        "old": {"jitter_x_range": (-0.004, -0.001), "jitter_y_range": (-0.004, 0.004)},
        "shifts": {
            "mild": {"jitter_x_range": (0.004, 0.010), "jitter_y_range": (-0.006, 0.006)},
            "wide": {"jitter_x_range": (0.006, 0.012), "jitter_y_range": (-0.008, 0.008)},
        },
    },
    "pick_cube": {
        "old": {"bx_range": (0.44, 0.50), "by_range": (-0.07, -0.02)},
        "shifts": {
            "mild": {"bx_range": (0.44, 0.52), "by_range": (0.02, 0.08)},
            "wide": {"bx_range": (0.42, 0.54), "by_range": (0.05, 0.12)},
        },
    },
    "place_in_bin": {
        "old": {
            "sx_range": (0.43, 0.48),
            "sy_range": (-0.09, -0.04),
            "bin_x_range": (0.43, 0.48),
            "bin_y_range": (0.04, 0.08),
        },
        "shifts": {
            "shift": {
                "sx_range": (0.48, 0.54),
                "sy_range": (-0.09, -0.04),
                "bin_x_range": (0.51, 0.57),
                "bin_y_range": (0.06, 0.12),
            },
            "swap": {
                "sx_range": (0.43, 0.50),
                "sy_range": (0.04, 0.09),
                "bin_x_range": (0.43, 0.50),
                "bin_y_range": (-0.09, -0.04),
            },
        },
    },
    "stack_cube": {
        "old": {
            "sx_range": (0.43, 0.48),
            "sy_range": (-0.08, -0.04),
            "bx_range": (0.43, 0.48),
            "by_range": (0.04, 0.07),
        },
        "shifts": {
            "shift": {
                "sx_range": (0.48, 0.54),
                "sy_range": (-0.08, -0.04),
                "bx_range": (0.50, 0.56),
                "by_range": (0.06, 0.11),
            },
            "swap": {
                "sx_range": (0.43, 0.50),
                "sy_range": (0.04, 0.08),
                "bx_range": (0.43, 0.50),
                "by_range": (-0.08, -0.04),
            },
        },
    },
}


def _noisy_rollout_clip(task: str, env_w, reset_seed: int, noise_scale: float, rng: np.random.Generator, options=None):
    """Roll out a controlled-noise expert trajectory to produce both successes and realistic near-miss failures."""
    spec = TASK_SPECS[task]
    h = int(spec["horizon"])
    act_dim = int(spec["action_dim"])
    _, info = env_w.reset(seed=reset_seed, options=options)
    pa = np.zeros(act_dim, dtype=np.float32)
    obs_seq = [px.pixel_obs_from_env(task, env_w, pa, 0, h)]
    # Optionally freeze or drift in late steps for realistic near-miss failures
    freeze_step = int(rng.integers(h // 3, max(h // 3 + 1, 2 * h // 3))) if noise_scale >= 0.7 else h + 1
    for t in range(1, h + 1):
        a = expert_action(task, info, t, rng)
        if t >= freeze_step:
            if task in ("place_in_bin", "stack_cube"):
                a = np.clip(np.array([-0.5, -0.5, 0.3, -1.0], dtype=np.float32) + rng.normal(0.0, 0.25, size=4), -1.0, 1.0).astype(np.float32)
            else:
                a = rng.uniform(-0.35, 0.35, size=act_dim).astype(np.float32)
        elif noise_scale > 0.0:
            a = np.clip(a + rng.normal(0.0, noise_scale, size=act_dim), -1.0, 1.0).astype(np.float32)
        _, _, _, _, info = env_w.step(a)
        obs_seq.append(px.pixel_obs_from_env(task, env_w, a, t, h))
    return px.clip_from_pixel_obs(obs_seq, h), int(bool(info["is_success"]))


def _select_audit_positions(
    radius: float,
    seed: int,
    anchor_feats: np.ndarray,
    anchor_scores: list[float],
    raw_thr: float,
    p1_meta: list[dict],
    fixed_k: int = 8,
    extra_k: int = 3,
) -> list[int]:
    sel_rng = np.random.default_rng(seed + 909)
    sel_positions = sorted(int(i) for i in sel_rng.choice(len(p1_meta), size=min(fixed_k, len(p1_meta)), replace=False))
    ver_base = DualSpeedCoVeR(radius, 0.10, conformal_mode="insample", lcb_beta=1.5, seed=seed)
    for fv, sc in zip(anchor_feats, anchor_scores, strict=True):
        ver_base.add_label(fv, 1, vlm_positive=(sc > raw_thr), is_anchor=True, audit_prob=1.0)
    for pos in sel_positions:
        pm = p1_meta[pos]
        ver_base.add_label(pm["feat"], pm["truth"], hard=(pm["raw_rew"] != pm["truth"]), vlm_positive=(pm["raw_rew"] > 0), is_anchor=False, audit_prob=fixed_k / len(p1_meta))
    q_base = float(ver_base.conformal_threshold(alpha=0.05))
    nov_base = float(ver_base.effective_novelty_threshold())

    cand = []
    for i, pm in enumerate(p1_meta):
        if i in sel_positions or not pm["raw_rew"]:
            continue
        if ver_base.head.alphas is None:
            accept, nov = True, 1.0
        else:
            m, s, nov = ver_base.head.predict(pm["feat"])
            accept = bool(m - ver_base.lcb_beta * s > q_base and nov <= nov_base)
        if accept:
            cand.append((i, float(nov)))
    cand.sort(key=lambda x: (-x[1], x[0]))
    extra = [i for i, _ in cand[:extra_k]]
    return sorted(sel_positions + extra)


def _fit_verifier(
    mode: str,
    radius: float,
    seed: int,
    anchor_feats: np.ndarray,
    anchor_scores: list[float],
    raw_thr: float,
    p1_meta: list[dict],
    audit_positions: list[int],
) -> DualSpeedCoVeR:
    if mode == "cover_old":
        ver = DualSpeedCoVeR(
            radius, 0.10, conformal_mode="insample", residual_prior_weight=0.0,
            require_vlm_pos=False, lcb_beta=1.5, hard_weight=2.0, seed=seed,
        )
    elif mode in ("cover_fixed_frozen", "cover_fixed_online4", "cover_fixed"):
        ver = DualSpeedCoVeR.make_calibrated(
            radius, 0.10, seed=seed, hard_weight=2.0,
        )
    else:
        raise ValueError(mode)

    ap = float(len(audit_positions) / max(1, len(p1_meta)))
    for fv, sc in zip(anchor_feats, anchor_scores, strict=True):
        pr = vlm_prior_from_score(sc, raw_thr, scale=ver.prior_scale)
        ver.add_label(fv, 1, vlm_prior=pr, vlm_positive=(sc > raw_thr), is_anchor=True, audit_prob=1.0)
    for pos in audit_positions:
        pm = p1_meta[pos]
        pr = vlm_prior_from_score(pm["score"], raw_thr, scale=ver.prior_scale)
        ver.add_label(
            pm["feat"], pm["truth"], hard=(pm["raw_rew"] != pm["truth"]),
            vlm_prior=pr, vlm_positive=(pm["raw_rew"] > 0), is_anchor=False, audit_prob=ap,
        )
    return ver


def _count_metrics(tp: int, fp: int, fn: int, tn: int, added_fp: int) -> dict:
    def ratio(a, b):
        return a / b if b else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, added_fp=added_fp,
                fpr=ratio(fp, fp + tn), recall=ratio(tp, tp + fn),
                precision=ratio(tp, tp + fp), accuracy=ratio(tp + tn, tp + fp + fn + tn),
                f1=ratio(2 * tp, 2 * tp + fp + fn))


def _cls_metrics(truths: list[int], preds: list[int], raws: list[int]) -> dict:
    counts = [0] * 4
    added_fp = 0
    for y, p, raw in zip(truths, preds, raws, strict=True):
        counts[2 * int(y) + int(p)] += 1
        added_fp += int(not raw and p and not y)
    tn, fp, fn, tp = counts
    return _count_metrics(tp, fp, fn, tn, added_fp)


def _pooled_metrics(rows):
    return _count_metrics(**{k: sum(r[k] for r in rows) for k in ("tp","fp","fn","tn","added_fp")})


def _pct(value):
    return "—" if value is None else f"{value * 100:.1f}%"


def _history_rewards(mode, history, confirmed, verifier, cutoff):
    """Fork intervention only. Never consult an unqueried simulator label."""
    if mode not in ("keep", "purge", "relabel"):
        raise ValueError(mode)
    rewards = []
    for row in history:
        idx = row["ep_idx"]
        if mode == "keep":
            reward = row["raw_rew"]
        elif idx in confirmed:
            reward = confirmed[idx]
        elif mode == "relabel":
            reward, _ = verifier.predict_online(row["feat"], row["score"], cutoff)
        else:
            reward = 0
        rewards.append(int(reward))
    return rewards


def _load_cached(path, protocol):
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    arms = doc.get("arms", {})
    if (doc.get("protocol") != protocol or set(arms) != set(protocol["arms"])
            or any(not r.get("curve") or r["curve"][-1]["rec_ep"] != protocol["recovery_eps"]
                   for r in arms.values())):
        raise ValueError(f"Incompatible or incomplete trial {path}. Use a new --output directory.")
    return doc


def _source_id():
    root = Path(px.__file__).parent
    files = [Path(__file__), Path(core.__file__), Path(__file__).with_name("spatial_shift.py"),
             Path(__file__).with_name("calibrate_prior.py"), *sorted(root.rglob("*.py")),
             *sorted((root / "envs" / "assets").glob("*.xml"))]
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def run_offline_ablation(output: Path, cal_dir: Path, tasks: list[str], seeds: list[int], *,
                         schedule: str = "fresh") -> dict:
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = USBScorer(DEFAULT_MODEL, device)
    methods = ("raw_vlm", "cover_old", "cover_fixed_frozen", "cover_fixed_online4")
    noise_cycle = (0.0, 0.15, 0.35, 0.55, 0.80, 1.00)

    per_task: dict[str, dict] = {}
    all_records = {m: {"truths": [], "preds": [], "automatic": [], "raws": [], "q_confs": [], "queries": 0} for m in methods}

    for task in tasks:
        spec = TASK_SPECS[task]
        cutoff = validate_calibration(json.loads((cal_dir / f"{task}.json").read_text()), task)
        t_rec = {m: {"truths": [], "preds": [], "automatic": [], "raws": [], "q_confs": [], "queries": 0} for m in methods}

        with make_task_env(task, render_size=px.IMAGE_SIZE) as env:
            for seed in seeds:
                rng = np.random.default_rng(seed + 1700)
                _, anchors, _ = px.collect_pixel_demos_and_anchors(task, env, seed, demo_count=1, anchor_count=5)
                a_pairs = [scorer.score_and_feature(c, instruction=spec["instruction"], feature_mode="visual", two_view=True) for c in anchors]
                a_scores = [float(p[0]) for p in a_pairs]
                a_feats = np.stack([p[1] for p in a_pairs])
                dmat = np.maximum(0.0, 1.0 - a_feats @ a_feats.T)
                np.fill_diagonal(dmat, np.inf)
                radius = float(np.median(dmat.min(axis=1)) / 2.0)

                sched = px.visual_schedule(seed + 6101, 80, schedule)
                clips_meta = []
                for idx, rseed in enumerate(sched):
                    ns = noise_cycle[idx % len(noise_cycle)]
                    clip, truth = _noisy_rollout_clip(task, env, rseed, ns, rng)
                    sc, feat = scorer.score_and_feature(clip, instruction=spec["instruction"], feature_mode="visual", two_view=True)
                    clips_meta.append({"score": float(sc), "feat": feat, "raw_rew": int(float(sc) > cutoff), "truth": truth})

                p1_meta = clips_meta[:25]
                p2_meta = clips_meta[25:]
                audit_pos = _select_audit_positions(radius, seed, a_feats, a_scores, cutoff, p1_meta)

                truths = [m["truth"] for m in p2_meta]
                raws = [m["raw_rew"] for m in p2_meta]

                # raw_vlm
                t_rec["raw_vlm"]["automatic"].extend(raws)
                all_records["raw_vlm"]["automatic"].extend(raws)
                t_rec["raw_vlm"]["truths"].extend(truths)
                t_rec["raw_vlm"]["preds"].extend(raws)
                t_rec["raw_vlm"]["raws"].extend(raws)
                all_records["raw_vlm"]["truths"].extend(truths)
                all_records["raw_vlm"]["preds"].extend(raws)
                all_records["raw_vlm"]["raws"].extend(raws)

                for mname in ("cover_old", "cover_fixed_frozen", "cover_fixed_online4"):
                    ver = _fit_verifier(mname, radius, seed, a_feats, a_scores, cutoff, p1_meta, audit_pos)
                    trig = OnlineAuditTrigger(max_queries=4, min_gap=3) if mname == "cover_fixed_online4" else None
                    q0 = float(ver.conformal_threshold(alpha=0.05))
                    t_rec[mname]["q_confs"].append(q0)
                    all_records[mname]["q_confs"].append(q0)
                    preds = []
                    for ep_i, row in enumerate(p2_meta, 1):
                        iss, info = ver.predict_online(row["feat"], row["score"], cutoff)
                        t_rec[mname]["automatic"].append(int(iss))
                        all_records[mname]["automatic"].append(int(iss))
                        if trig is not None and trig.should_query(ep_i, vlm_pos=bool(row["raw_rew"]), issued=iss, reason=info["reason"]):
                            trig.confirm(ver, ep_i, row["feat"], row["truth"], row["score"], cutoff, reason=info["reason"])
                            iss = row["truth"]
                        preds.append(int(iss))
                    q_used = trig.used if trig is not None else 0
                    t_rec[mname]["queries"] += q_used
                    all_records[mname]["queries"] += q_used
                    t_rec[mname]["truths"].extend(truths)
                    t_rec[mname]["preds"].extend(preds)
                    t_rec[mname]["raws"].extend(raws)
                    all_records[mname]["truths"].extend(truths)
                    all_records[mname]["preds"].extend(preds)
                    all_records[mname]["raws"].extend(raws)

        per_task[task] = {}
        for mname in methods:
            cm = _cls_metrics(t_rec[mname]["truths"], t_rec[mname]["preds"], t_rec[mname]["raws"])
            cm["before_query"] = _cls_metrics(t_rec[mname]["truths"], t_rec[mname]["automatic"], t_rec[mname]["raws"])
            cm["q_conf_mean"] = float(mean(t_rec[mname]["q_confs"])) if t_rec[mname]["q_confs"] else None
            cm["online_queries"] = int(t_rec[mname]["queries"])
            per_task[task][mname] = cm

    overall = {}
    for mname in methods:
        cm = _cls_metrics(all_records[mname]["truths"], all_records[mname]["preds"], all_records[mname]["raws"])
        cm["before_query"] = _cls_metrics(all_records[mname]["truths"], all_records[mname]["automatic"], all_records[mname]["raws"])
        cm["q_conf_mean"] = float(mean(all_records[mname]["q_confs"])) if all_records[mname]["q_confs"] else None
        cm["online_queries"] = int(all_records[mname]["queries"])
        overall[mname] = cm

    out = {"tasks": tasks, "seeds": seeds, "schedule": schedule, "per_task": per_task, "overall": overall}
    (output / "offline_head_ablation.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Offline CoVeR Head Ablation (identical clips) ===")
    print(f"{'task':14s} {'method':20s} | {'FPR':>6s} {'Rec':>6s} {'Acc':>6s} {'F1':>6s} | {'addFP':>5s} {'qConf':>6s} {'onQ':>3s}")
    for task in tasks:
        for mname in methods:
            c = per_task[task][mname]
            qc = f"{c['q_conf_mean']:.3f}" if c["q_conf_mean"] is not None else "  -  "
            print(f"{task:14s} {mname:20s} | {_pct(c['fpr']):>6s} {_pct(c['recall']):>6s} {_pct(c['accuracy']):>6s} {_pct(c['f1']):>6s} | {c['added_fp']:5d} {qc:>6s} {c['online_queries']:3d}")
    print("--- OVERALL ---")
    for mname in methods:
        c = overall[mname]
        qc = f"{c['q_conf_mean']:.3f}" if c["q_conf_mean"] is not None else "  -  "
        print(f"{'OVERALL':14s} {mname:20s} | {_pct(c['fpr']):>6s} {_pct(c['recall']):>6s} {_pct(c['accuracy']):>6s} {_pct(c['f1']):>6s} | {c['added_fp']:5d} {qc:>6s} {c['online_queries']:3d}")
    return out


HISTORY_CONTROLS = {"keep": "cover_fixed_future_only", "purge": "cover_fixed", "relabel": "cover_fixed_relabel"}


def run_closed_loop_visual(
    output: Path,
    cal_dir: Path,
    scenarios: list[tuple[str, str | None]],
    seeds: list[int],
    *,
    demo_count: int,
    bc_steps: int | None,
    poison_eps: int,
    recovery_eps: int,
    demo_pct: int | None,
    profile: str = "original",
    critic_steps: int | None = None,
    schedule: str = "fresh",
    history_controls: bool = True,
) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = None
    if min(poison_eps, recovery_eps) <= 0:
        raise ValueError("Both phases require at least one episode")
    bc_steps, critic_steps, demo_pct = px.visual_setup(profile, bc_steps, critic_steps, demo_pct)
    tuning = px.ONLINE_PROFILES[profile]
    arms = ["oracle", "raw_vlm", "cover_old", "cover_fixed_frozen", "cover_fixed", "zero"]
    if history_controls:
        arms.extend([HISTORY_CONTROLS["keep"], HISTORY_CONTROLS["relabel"]])
    protocol = dict(source=_source_id(), model=str(DEFAULT_MODEL), arms=arms,
                    profile=profile, tuning=asdict(tuning), schedule=schedule, demo_count=demo_count,
                    demo_pct=demo_pct, bc_steps=bc_steps, critic_steps=critic_steps,
                    poison_eps=poison_eps, recovery_eps=recovery_eps,
                    eval_seeds=list(EVAL_SEEDS), final_seeds=list(core.FINAL_SEEDS))
    all_runs = []

    for task, shift_name in scenarios:
        spec = TASK_SPECS[task]
        h = int(spec["horizon"])
        n_upd = int(spec["updates"])
        cutoff = validate_calibration(json.loads((cal_dir / f"{task}.json").read_text()), task)
        old_opts = REGION_CONFIGS[task]["old"] if shift_name else None
        new_opts = REGION_CONFIGS[task]["shifts"][shift_name] if shift_name else None
        sc_name = f"{task}_{shift_name}" if shift_name else task

        with make_task_env(task, render_size=px.IMAGE_SIZE) as ew, make_task_env(task, render_size=px.IMAGE_SIZE) as evw:
            for seed in seeds:
                dest = output / f"visual_{sc_name}_seed{seed}.json"
                run_protocol = dict(protocol, scenario=sc_name, seed=seed, cutoff=cutoff,
                                    calibration=hashlib.sha256((cal_dir / f"{task}.json").read_bytes()).hexdigest())
                cached = _load_cached(dest, run_protocol)
                if cached is not None:
                    all_runs.append(cached)
                    continue
                if scorer is None:
                    scorer = USBScorer(DEFAULT_MODEL, device)

                t0 = time.perf_counter()
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)

                demos, anchors, demo_ids = px.collect_pixel_demos_and_anchors(
                    task, ew, seed, demo_count=demo_count, anchor_count=5, options=old_opts
                )
                a_pairs = [scorer.score_and_feature(c, instruction=spec["instruction"], feature_mode="visual", two_view=True) for c in anchors]
                a_scores = [float(p[0]) for p in a_pairs]
                a_feats = np.stack([p[1] for p in a_pairs])
                dmat = np.maximum(0.0, 1.0 - a_feats @ a_feats.T)
                np.fill_diagonal(dmat, np.inf)
                radius = float(np.median(dmat.min(axis=1)) / 2.0)

                base_agent = px.new_pixel_sac_learner(task, seed, device)
                bc_stats = px.bc_warmstart(
                    base_agent, demos, steps=bc_steps, batch_size=64, lr=3e-4, seed=seed, device=device, use_drq=True
                )
                px.critic_warmstart(
                    base_agent, demos, steps=critic_steps, batch_size=64, seed=seed, device=device, use_drq=True
                )
                bc_eval = px.evaluate_pixel_policy(task, evw, base_agent, device, seeds=EVAL_SEEDS, options=new_opts)

                # Phase 1: 25 autonomous raw-VLM episodes
                p1_buf = px.PixelReplayBuffer(
                    capacity_episodes=poison_eps + recovery_eps + 4,
                    horizon=h,
                    proprio_dim=px.proprio_dim_for_task(task),
                    action_dim=int(spec["action_dim"]),
                )
                p1_batches = px.make_pixel_batches(
                    demos, p1_buf, np.random.default_rng(seed + 50), device,
                    batch_size=64, demo_pct=demo_pct, use_drq=True,
                )
                sched = px.visual_schedule(seed + 7701, poison_eps + recovery_eps, schedule)
                p1_meta = []
                for ep in range(1, poison_eps + 1):
                    obs_seq, acts, info = px.rollout_pixel_episode(
                        task, ew, sched[ep - 1], base_agent, device, options=new_opts, deterministic=False
                    )
                    clip = px.clip_from_pixel_obs(obs_seq, h)
                    sc, feat = scorer.score_and_feature(clip, instruction=spec["instruction"], feature_mode="visual", two_view=True)
                    raw_rew = int(float(sc) > cutoff)
                    truth = int(info["terminal_success"])
                    ep_idx = p1_buf.append(obs_seq, acts, float(raw_rew))
                    p1_meta.append({"ep": ep, "ep_idx": ep_idx, "score": float(sc), "feat": feat, "raw_rew": raw_rew, "truth": truth})
                    px.train_pixel_updates(base_agent, p1_batches, n_upd, critic_only=(p1_buf.size <= 2), tuning=tuning)

                pre_eval = px.evaluate_pixel_policy(task, evw, base_agent, device, seeds=EVAL_SEEDS, options=new_opts)
                audit_pos = _select_audit_positions(radius, seed, a_feats, a_scores, cutoff, p1_meta)
                confirmed = {p1_meta[pos]["ep_idx"]: p1_meta[pos]["truth"] for pos in audit_pos}

                snap_py = random.getstate()
                snap_np = np.random.get_state()
                snap_torch = torch.random.get_rng_state()
                snap_cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

                arms_out = {}
                for arm in arms:
                    random.setstate(snap_py)
                    np.random.set_state(snap_np)
                    torch.random.set_rng_state(snap_torch)
                    if snap_cuda is not None:
                        torch.cuda.set_rng_state(snap_cuda, device)

                    agent = deepcopy(base_agent)
                    replay = p1_buf.clone()
                    ver = None
                    trig = None
                    mode = next((k for k,v in HISTORY_CONTROLS.items() if v == arm), "purge")
                    if arm.startswith("cover_"):
                        variant = "cover_fixed" if arm in HISTORY_CONTROLS.values() else arm
                        ver = _fit_verifier(variant, radius, seed, a_feats, a_scores, cutoff, p1_meta, audit_pos)
                        if arm in HISTORY_CONTROLS.values():
                            trig = OnlineAuditTrigger(max_queries=4, min_gap=3)
                    history = _history_rewards(mode, p1_meta, confirmed, ver, cutoff)
                    for pm, reward in zip(p1_meta, history, strict=True):
                        replay.relabel_terminal(pm["ep_idx"], reward)

                    samples = core.Exposure()
                    for pm in p1_meta:
                        samples.truth[replay.terminal_index(pm["ep_idx"])] = pm["truth"]
                    batches = px.make_pixel_batches(
                        demos, replay, np.random.default_rng(seed + 100), device,
                        batch_size=64, demo_pct=demo_pct, use_drq=True, observer=samples,
                    )

                    curve = []
                    truths_p2, preds_p2, raws_p2, automatic = [], [], [], []
                    for rec_ep in range(1, recovery_eps + 1):
                        ep = poison_eps + rec_ep
                        obs_seq, acts, info = px.rollout_pixel_episode(
                            task, ew, sched[ep - 1], agent, device, options=new_opts, deterministic=False
                        )
                        truth = int(info["terminal_success"])
                        clip = px.clip_from_pixel_obs(obs_seq, h)
                        sc, feat = scorer.score_and_feature(clip, instruction=spec["instruction"], feature_mode="visual", two_view=True)
                        raw_pred = int(float(sc) > cutoff)

                        if arm == "oracle":
                            issued = truth
                        elif arm == "raw_vlm":
                            issued = raw_pred
                        elif arm == "zero":
                            issued = 0
                        else:
                            issued, pinfo = ver.predict_online(feat, float(sc), cutoff)
                        automatic.append(int(issued))
                        if trig is not None and trig.should_query(
                            rec_ep, vlm_pos=bool(raw_pred), issued=issued, reason=pinfo["reason"]
                        ):
                            trig.confirm(ver, rec_ep, feat, truth, float(sc), cutoff, reason=pinfo["reason"])
                            issued = truth

                        truths_p2.append(truth)
                        preds_p2.append(int(issued))
                        raws_p2.append(raw_pred)

                        ep_idx = replay.append(obs_seq, acts, float(issued))
                        samples.truth[replay.terminal_index(ep_idx)] = truth
                        px.train_pixel_updates(agent, batches, n_upd, tuning=tuning)
                        if rec_ep % 5 == 0 or rec_ep == recovery_eps:
                            ev = px.evaluate_pixel_policy(task, evw, agent, device, seeds=EVAL_SEEDS, options=new_opts)
                            curve.append({"rec_ep": rec_ep, "rate": ev["rate"], "terminal": ev["terminal"]})

                    hld = px.evaluate_pixel_policy(task, evw, agent, device, seeds=core.FINAL_SEEDS, options=new_opts)
                    rates = [c["rate"] for c in curve]
                    cm = _cls_metrics(truths_p2, preds_p2, raws_p2)
                    arms_out[arm] = {
                        "history_mode": mode,
                        "history_rewards": history,
                        "history": _cls_metrics([p["truth"] for p in p1_meta], history, [p["raw_rew"] for p in p1_meta]),
                        "before_query": _cls_metrics(truths_p2, automatic, raws_p2),
                        "actor_steps": getattr(agent, "pixel_actor_steps", 0),
                        "auc": float(mean(rates)),
                        "last2": float(mean(rates[-2:])),
                        "heldout": float(hld["rate"]),
                        "held3": float(hld["held3"] / hld["n"]),
                        "train_succ": int(sum(truths_p2)),
                        "sampled_fp": int(samples.fp),
                        "sampled_fn": int(samples.fn),
                        "online_queries": int(trig.used) if trig is not None else 0,
                        "q_conf_final": float(ver.conformal_threshold(alpha=0.05)) if ver is not None else None,
                        **cm,
                        "curve": curve,
                    }

                run_doc = {
                    "protocol": run_protocol, "resets": sched, "demo_ids": demo_ids,
                    "history_audits": audit_pos, "bc_loss": bc_stats["final_loss"],
                    "scenario": sc_name,
                    "task": task,
                    "shift": shift_name,
                    "seed": seed,
                    "demo_count": demo_count,
                    "demo_pct": demo_pct,
                    "bc_steps": bc_steps,
                    "bc_eval_rate": bc_eval["rate"],
                    "pre_eval_rate": pre_eval["rate"],
                    "p1_true_succ": int(sum(pm["truth"] for pm in p1_meta)),
                    "p1_raw_fp": int(sum(pm["raw_rew"] and not pm["truth"] for pm in p1_meta)),
                    "p1_confirmed_tp": int(sum(confirmed.values())),
                    "p1_queries": len(audit_pos),
                    "wall_s": float(time.perf_counter() - t0),
                    "arms": arms_out,
                }
                core._write_json_atomic(dest, run_doc)
                all_runs.append(run_doc)
                print(
                    f"Done visual {sc_name} seed={seed} (bc={bc_eval['rate']*100:.0f}%, pre={pre_eval['rate']*100:.0f}%) | "
                    + " ".join(f"{a}={arms_out[a]['heldout']*100:.0f}%({arms_out[a]['auc']*100:.0f}%)" for a in arms),
                    flush=True,
                )

    summary = summarize_runs(all_runs)
    core._write_json_atomic(output / "summary.json", summary)
    _write_readme(output, summary)
    return summary


def summarize_runs(runs):
    """Micro-average reward counts, equal-weight policy runs. Also reads the archived v1 data."""
    if not runs:
        raise ValueError("No completed trials")

    def settings(r):
        cfg = r.get("protocol", {})
        lengths = {a["curve"][-1]["rec_ep"] for a in r["arms"].values()}
        if len(lengths) != 1:
            raise ValueError("Mixed recovery lengths")
        return dict(demo_count=r["demo_count"], demo_pct=r["demo_pct"], bc_steps=r["bc_steps"],
                    recovery_eps=lengths.pop(), schedule=cfg.get("schedule","legacy"),
                    profile=cfg.get("profile","original"), poison_eps=cfg.get("poison_eps"),
                    source=cfg.get("source"), tuning=cfg.get("tuning"),
                    critic_steps=cfg.get("critic_steps"), arms=list(r["arms"]))

    config = settings(runs[0])
    scenarios = list(dict.fromkeys(r["scenario"] for r in runs))
    seeds = sorted({r["seed"] for r in runs})
    keys = {(r["scenario"],r["seed"]) for r in runs}
    if (len(keys) != len(runs) or len(keys) != len(seeds) * len(scenarios)
            or any(settings(r) != config for r in runs)):
        raise ValueError("Duplicate, incomplete or incompatible visual trials")

    def aggregate(group):
        arms = {}
        for name in config["arms"]:
            rows = [r["arms"][name] for r in group]
            result = _pooled_metrics(rows)
            result.update({k: mean(row[k] for row in rows) for k in ("auc","last2","heldout","held3")})
            result.update({k: sum(row[k] for row in rows) for k in ("sampled_fp","online_queries")})
            if all("before_query" in r for r in rows):
                result["before_query"] = _pooled_metrics([r["before_query"] for r in rows])
            if all("history" in r for r in rows):
                result["history"] = _pooled_metrics([r["history"] for r in rows])
            arms[name] = result
        return dict(bc_eval=mean(r["bc_eval_rate"] for r in group),
                    pre_eval=mean(r["pre_eval_rate"] for r in group),
                    p1_queries=sum(r["p1_queries"] for r in group), arms=arms)

    by_scenario = {sc: aggregate([r for r in runs if r["scenario"] == sc]) for sc in scenarios}
    overall = aggregate(runs)
    return dict(scenarios=scenarios, seeds=seeds, config=config, by_scenario=by_scenario,
                overall=overall["arms"], p1_queries=overall["p1_queries"])


def _write_readme(output: Path, summary: dict) -> None:
    cfg = summary["config"]
    md = [
        "# 双相机视觉 SAC 与 CoVeR 评测", "",
        f"每组使用 {cfg['demo_count']} 条示范，回放中示范占 {cfg['demo_pct']}%，"
        f"BC 预热 {cfg['bc_steps']} 步，恢复阶段 {cfg['recovery_eps']} 轮。"
        f"策略配置 `{cfg['profile']}`，起点方案 `{cfg['schedule']}`，训练种子 {summary['seeds']}。",
        ("每个训练种子的前期轮数在旧日志中未单独记录。" if cfg["poison_eps"] is None else
         f"前期使用原始 VLM 奖励 {cfg['poison_eps']} 轮，Critic 预热 {cfg['critic_steps']} 步。"),
        "策略输入包括正面和侧面两路 128×128 RGB、机械臂本体状态、上一步动作和时钟。"
        "动作由视觉 SAC 生成。VLM 使用独立脚本视频校准，核验在仿真中由真值代答。",
        "",
        "## 闭环策略与发奖质量", "",
        "恢复期均值取各检查点成功率的平均，末段取最后两次。每个种子用 12 个固定留出起点评估，"
        "持续成功要求最后三步均成功。分类指标汇总全部 TP、FP、FN、TN 后计算，分母为零记为 —。"
        "各组策略产生的轨迹可能不同。错奖抽样包含重复采样。每行统计实际发奖，含模拟核验后的纠正。",
        "",
        f"各组共享前期核验，共 {summary['p1_queries']} 次。在线核验单独计数。"
        "zero 仅把恢复期新奖励置零，保留示范及已核实的历史成功。",
        "",
        "| 场景 | 方法 | 恢复期均值 | 末段 | 留出 | 持续成功 | FP/失败 | FPR | TP/成功 | 召回 | 新增 FP | 错奖抽样 | 在线核验 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    groups = [(sc, b["arms"]) for sc,b in summary["by_scenario"].items()] + [("合计", summary["overall"])]
    for sc, arms in groups:
        for name, a in arms.items():
            md.append(f"| {sc} | `{name}` | {_pct(a['auc'])} | {_pct(a['last2'])} | {_pct(a['heldout'])} | "
                      f"{_pct(a['held3'])} | {a['fp']}/{a['fp']+a['tn']} | {_pct(a['fpr'])} | "
                      f"{a['tp']}/{a['tp']+a['fn']} | {_pct(a['recall'])} | {a['added_fp']} | "
                      f"{a['sampled_fp']} | {a['online_queries']} |")
    if "cover_fixed_relabel" in summary["overall"]:
        md += ["", "## 同一核验头下的历史处理对照", "",
               "keep 保留历史原奖，purge 只保留已核实的成功，relabel 在分叉时用同一核验头重评未核验历史。"
               "三组均允许后续在线核验。自动判定指标在本条答复写回前统计。", "",
               "| 历史处理 | 保留 TP | 残留 FP | 自动 FPR | 自动召回 |",
               "|---|---:|---:|---:|---:|"]
        for mode, name in HISTORY_CONTROLS.items():
            row = summary["overall"][name]
            hist, pre = row["history"], row["before_query"]
            md.append(f"| {mode} | {hist['tp']} | {hist['fp']} | {_pct(pre['fpr'])} | {_pct(pre['recall'])} |")
    for name in ("offline_head_ablation.json", "control_sanity.json"):
        if (output / name).exists():
            md.extend(["", f"独立实验记录见 [{name}]({name})。"])
    (output / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "closed_loop", "summarize"), required=True)
    parser.add_argument("--output", type=Path, default=Path("results/visual_cover_v2"))
    parser.add_argument("--cal-dir", type=Path, default=Path("results/calibration"))
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--shift-specs", nargs="+", default=[], help="Extra shifted scenarios: task:shift")
    parser.add_argument("--seeds", nargs="+", type=int, default=[251, 257])
    parser.add_argument("--demo-count", type=int, default=15)
    parser.add_argument("--bc-steps", type=int)
    parser.add_argument("--critic-steps", type=int)
    parser.add_argument("--poison-eps", type=int, default=25)
    parser.add_argument("--recovery-eps", type=int, default=45)
    parser.add_argument("--demo-pct", type=int)
    parser.add_argument("--profile", choices=tuple(px.ONLINE_PROFILES), help="Default rlpd, or original with explicit warmup")
    parser.add_argument("--schedule", choices=("legacy", "fresh"), default="fresh")
    parser.add_argument("--no-history-controls", action="store_true")
    parser.add_argument("--input", type=Path, help="Archived trials for summarize mode")
    args = parser.parse_args()

    if args.mode == "summarize":
        path = args.input or args.output
        docs = [json.loads(p.read_text()) for p in sorted(path.glob("visual_*_seed*.json"))]
        summary = summarize_runs(docs)
        core._write_json_atomic(args.output / "summary.json", summary)
        _write_readme(args.output, summary)
    elif args.mode == "offline":
        run_offline_ablation(args.output, args.cal_dir, args.tasks, args.seeds, schedule=args.schedule)
    else:
        scenarios: list[tuple[str, str | None]] = [(t, None) for t in args.tasks]
        for item in args.shift_specs:
            t, sh = item.split(":")
            scenarios.append((t, sh))
        profile = args.profile or ("original" if args.bc_steps or args.critic_steps else "rlpd")
        run_closed_loop_visual(
            args.output,
            args.cal_dir,
            scenarios,
            args.seeds,
            demo_count=args.demo_count,
            bc_steps=args.bc_steps,
            poison_eps=args.poison_eps,
            recovery_eps=args.recovery_eps,
            demo_pct=args.demo_pct, profile=profile, schedule=args.schedule, critic_steps=args.critic_steps,
            history_controls=not args.no_history_controls,
        )


if __name__ == "__main__":
    main()
