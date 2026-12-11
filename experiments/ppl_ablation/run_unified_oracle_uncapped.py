"""Unified oracle early-stop, uncapped Pareto & natural query-convergence MuJoCo benchmark (5 tasks x 5 seeds)."""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
MULTITASK_DIR = EXP_DIR / "multitask_sim"
for d in (SCRIPT_DIR, MULTITASK_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from lerobot.rl.buffer import ReplayBuffer  # noqa: E402
from run_multitask_benchmark import (  # noqa: E402
    eval_held_out_task,
    generate_task_demos,
    make_schedule,
    rollout_episode,
    score_task_video,
)

from cover.conformal_purify import ConformalPurifier  # noqa: E402
from cover.envs import TASK_SPECS, make_task_env  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.ood_ppl import OODPerplexityGate, binary_ppl, extract_vlm_logits  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, RESULTS_DIR  # noqa: E402
from cover.risk_verify import OnlineFalsePositiveRisk  # noqa: E402
from cover.rl_sac import OBS_KEY, make_rlpd_uniform_iter, new_sac_learner as new_learner  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402

DEFAULT_TASKS = ["usb_insertion", "pick_cube", "push_cube", "place_in_bin", "stack_cube"]
DEFAULT_SEEDS = [19, 23, 29, 31, 37]
DEFAULT_ARMS = (
    "oracle",
    "raw_vlm",
    "cover_v3_free",
    "ood_ppl_nofuse_th045",
    "ood_ppl_fused_th025",
    "ood_ppl_fused_th045",
)
UNIFIED_REF_DIR = RESULTS_DIR / "unified_early_stop"


def make_uncapped_spec(arm: str) -> dict:
    """Return normalized configuration dictionary for an uncapped unified-oracle arm."""
    if arm == "oracle":
        return {"arm": arm, "kind": "oracle", "fuse_head": False, "theta": None}
    if arm == "raw_vlm":
        return {"arm": arm, "kind": "raw_vlm", "fuse_head": False, "theta": None}
    if arm == "cover_v3_free":
        return {"arm": arm, "kind": "cover_v3_free", "fuse_head": False, "theta": None}
    if arm == "ood_ppl_nofuse_th045":
        return {"arm": arm, "kind": "ood_ppl", "fuse_head": False, "theta": 0.45}
    if arm == "ood_ppl_fused_th025":
        return {"arm": arm, "kind": "ood_ppl", "fuse_head": True, "theta": 0.25}
    if arm == "ood_ppl_fused_th045":
        return {"arm": arm, "kind": "ood_ppl", "fuse_head": True, "theta": 0.45}
    raise ValueError(f"Unknown uncapped arm: {arm}")


def build_uncapped_gate(arm: str, *, ood_lambda: float = 4.0) -> OODPerplexityGate | None:
    """Construct a fixed-theta OODPerplexityGate (dynamic_tau=False) for OOD-PPL arms."""
    spec = make_uncapped_spec(arm)
    if spec["kind"] != "ood_ppl":
        return None
    theta_fixed = float(spec["theta"])
    gate = OODPerplexityGate(
        ood_lambda=float(ood_lambda),
        use_ood=True,
        use_relevance_gate=True,
        fuse_head=bool(spec["fuse_head"]),
        dynamic_tau=False,
    )
    gate.theta = theta_fixed
    gate.tau = binary_ppl(theta_fixed, 1.0)
    return gate


def compute_query_decay(query_eps: list[int], n_eps: int, n_bins: int = 5) -> dict:
    """Compute query rates across 3 equal episode thirds and `n_bins` contiguous progress bins."""
    if n_eps <= 0:
        return {"q_rate_t1": 0.0, "q_rate_t2": 0.0, "q_rate_t3": 0.0, "query_rate_bins": [0.0] * n_bins}

    third_q = [0, 0, 0]
    third_n = [0, 0, 0]
    bin_q = [0] * n_bins
    bin_n = [0] * n_bins
    q_set = set(int(e) for e in query_eps)

    for ep in range(1, n_eps + 1):
        t_idx = min(2, ((ep - 1) * 3) // n_eps)
        b_idx = min(n_bins - 1, ((ep - 1) * n_bins) // n_eps)
        third_n[t_idx] += 1
        bin_n[b_idx] += 1
        if ep in q_set:
            third_q[t_idx] += 1
            bin_q[b_idx] += 1

    return {
        "q_rate_t1": float(third_q[0] / max(1, third_n[0])),
        "q_rate_t2": float(third_q[1] / max(1, third_n[1])),
        "q_rate_t3": float(third_q[2] / max(1, third_n[2])),
        "query_rate_bins": [float(bin_q[i] / max(1, bin_n[i])) for i in range(n_bins)],
    }


def _normalize_ref_record(rec: dict, arm: str) -> dict:
    assert rec.get("early_stop_mode") == "oracle", f"Reference record for {arm} is not oracle early-stop"
    n_eps = int(rec["episodes"])
    train_full = int(rec["train_full"])
    issued_tp = int(rec["issued_tp"])
    fn = int(rec.get("issued_fn", rec.get("fn", train_full - issued_tp)))
    out = dict(rec)
    out["fn"] = fn
    out["tp_recall"] = float(issued_tp / train_full) if train_full > 0 else None
    out["auto_judge_acc"] = float(rec["judge_acc"]) if arm == "raw_vlm" else None
    out["queries"] = 0
    out["live_queries"] = 0
    out["hist_queries"] = 0
    out["query_rate"] = 0.0
    out["live_query_rate"] = 0.0
    out["hist_query_rate"] = 0.0
    out["human_label_rate"] = 1.0 if arm == "oracle" else 0.0
    out["query_eps"] = []
    out["live_query_eps"] = []
    out["query_ep_mean"] = None
    out["query_ep_p90"] = None
    out["last_query_ep"] = None
    out["q_rate_t1"] = 0.0
    out["q_rate_t2"] = 0.0
    out["q_rate_t3"] = 0.0
    out["live_q_rate_t1"] = 0.0
    out["live_q_rate_t2"] = 0.0
    out["live_q_rate_t3"] = 0.0
    out["query_rate_bins"] = [0.0] * 5
    out["live_query_rate_bins"] = [0.0] * 5
    out["reused_ref"] = True
    out.setdefault("episodes", n_eps)
    return out


def load_unified_oracle_refs(task: str, seeds: list[int]) -> dict[str, dict]:
    """Reuse existing unified_early_stop oracle/raw_vlm runs for pick_cube and place_in_bin if present."""
    ref_path = UNIFIED_REF_DIR / f"{task}_oracle" / f"{task}_results.json"
    if not ref_path.is_file():
        return {}
    raw = json.loads(ref_path.read_text())
    out = {}
    for s in seeds:
        s_key = str(s)
        if s_key not in raw:
            continue
        out[s_key] = {}
        for arm in ("oracle", "raw_vlm"):
            if arm in raw[s_key]:
                out[s_key][arm] = _normalize_ref_record(raw[s_key][arm], arm)
    return out


def run_uncapped_arm(
    task: str,
    seed: int,
    arm: str,
    ew,
    evw,
    demos: list[tuple],
    anchor_scores: list[float],
    anchor_feats: np.ndarray,
    scorer: USBScorer | None,
    embed: DINOv2VideoFeatures | None,
    *,
    ood_lambda: float = 4.0,
) -> dict:
    """Run one task/seed/arm under unified `oracle` early stop and no hard query cap."""
    arm_spec = make_uncapped_spec(arm)
    kind = arm_spec["kind"]
    spec = TASK_SPECS[task]
    n_eps = spec["episodes"]
    n_upd = spec["updates"]
    sched = make_schedule(seed, n_eps)

    demo_buf = ReplayBuffer(capacity=len(demos) + 64, device="cpu", use_drq=False)
    replay = ReplayBuffer(capacity=20000, device="cpu", use_drq=False)
    for tr in demos:
        demo_buf.add(*tr)
        replay.add(*tr)

    policy, learner = new_learner(
        spec["state_dim"],
        spec["action_dim"],
        seed,
        discount=spec["discount"],
        temperature_init=spec["temp_init"],
        target_entropy=spec["target_entropy"],
    )

    verifier = risk = purifier = None
    gate = build_uncapped_gate(arm, ood_lambda=ood_lambda)
    if kind in ("cover_v3_free", "ood_ppl"):
        dmat = np.maximum(0.0, 1.0 - anchor_feats @ anchor_feats.T)
        np.fill_diagonal(dmat, np.inf)
        radius = float(np.median(dmat.min(axis=1)) / 2.0)
        verifier = DualSpeedCoVeR(
            radius,
            0.10,
            gray_width=0.50,
            gray_probability=1.0,
            pos_margin=0.30,
            neg_margin=0.30,
            lcb_beta=1.5,
            novelty_threshold=0.12,
            hard_weight=2.0,
            seed=seed,
        )
        for a_vec in anchor_feats:
            verifier.add_label(a_vec, 1)
        thr_init = float(np.nextafter(min(anchor_scores), -np.inf))
        risk = OnlineFalsePositiveRisk(thr_init, target=0.05, step=0.1, audit_floor=0.10, fn_step=0.10)
        purifier = ConformalPurifier(
            verifier, replay_capacity=20000, alpha=0.05, unlearn_passes=2, unlearn_weight=1.0, seed=seed
        )
        batches = (
            purifier.sample_batch(replay, demo_buf, batch_size=64, obs_key=OBS_KEY, use_epistemic_weights=True)
            for _ in iter(int, 1)
        )
    else:
        thr_init = float(np.nextafter(min(anchor_scores), -np.inf)) if anchor_scores else 0.0
        batches = make_rlpd_uniform_iter(demo_buf, replay, np.random.default_rng(seed), batch_size=64)

    audit_rng = random.Random(seed + 10_000)
    traj_end_indices, past_truth = [], []
    judge_correct = auto_correct = auto_total = issued_fp = issued_tp = 0
    queries = live_queries = hist_queries = revoked_tot = restored_tot = 0
    query_eps: list[int] = []
    live_query_eps: list[int] = []
    q_hist: list[float] = []
    fg_ms_all: list[float] = []
    eval_curve = {}

    for ep in range(1, n_eps + 1):
        trans, info, video, fg_ms = rollout_episode(
            task, ew, sched[ep - 1], policy, mode="stochastic", early_stop="oracle", capture=(kind != "oracle")
        )
        fg_ms_all.extend(fg_ms)
        truth = int(info["is_success"])
        cur_label = hist_label = None
        feat = score = None

        if kind == "oracle":
            issued = truth
        elif kind == "raw_vlm":
            with torch.random.fork_rng(devices=[]):
                score = score_task_video(scorer, video, spec["instruction"])
            issued = int(score > thr_init)
        elif kind == "cover_v3_free":
            with torch.random.fork_rng(devices=[]):
                score = score_task_video(scorer, video, spec["instruction"])
                feat = embed(video)
            thr = risk.threshold
            prov, prob, _ = verifier.propose(feat, score, thr, critic_high=False)
            if audit_rng.random() < prob:
                cur_label = truth
                queries += 1
                live_queries += 1
                query_eps.append(ep)
                live_query_eps.append(ep)
                verifier.add_label(feat, cur_label, hard=(prov != cur_label))
            elif (ep - 1) % 8 == 0:
                rec = purifier.select_value_aware_history(replay, learner, obs_key=OBS_KEY)
                if rec is not None:
                    hist_label = past_truth[rec.ep_id - 1]
                    queries += 1
                    hist_queries += 1
                    query_eps.append(ep)
                    purifier.confirm_history_trajectory(rec, hist_label)

            issued = cur_label if cur_label is not None else prov
            risk.observe(accepted=prov, probability=prob, label=cur_label, issued=issued, vlm_positive=(score > thr))
            if cur_label is not None or hist_label is not None:
                rev, res, _ = purifier.purify_replay(replay, allow_soft_restore=False, queue_mode="reverse")
                revoked_tot += rev
                restored_tot += res
        else:
            # Uncapped OOD-PPL arms (fixed theta, no dynamic clamp/cap)
            with torch.random.fork_rng(devices=[]):
                vlm_res = extract_vlm_logits(scorer, video, spec["instruction"])
                feat = embed(video)
            score = vlm_res["score"]
            z_diff = vlm_res["z_diff"]

            with torch.no_grad():
                q_term = float(learner._critic_forward(trans[-1][0], trans[-1][1], use_target=True).min(dim=0).values.item())
            critic_high = (len(q_hist) >= 10) and (q_term > max(0.35, float(np.quantile(q_hist, 0.80))))
            q_hist.append(q_term)

            thr = risk.threshold
            gres = gate.evaluate(verifier, feat, score, thr, z_diff, critic_high=critic_high)
            prov = gres["prov"]

            if gres["want_query"]:
                cur_label = truth
                queries += 1
                live_queries += 1
                query_eps.append(ep)
                live_query_eps.append(ep)
                verifier.add_label(feat, cur_label, hard=(prov != cur_label))
            elif (ep - 1) % 8 == 0:
                rec = purifier.select_value_aware_history(replay, learner, obs_key=OBS_KEY)
                if rec is not None:
                    hist_label = past_truth[rec.ep_id - 1]
                    queries += 1
                    hist_queries += 1
                    query_eps.append(ep)
                    purifier.confirm_history_trajectory(rec, hist_label)

            issued = cur_label if cur_label is not None else prov
            risk.observe(
                accepted=prov,
                probability=(1.0 if gres["want_query"] else 0.0),
                label=cur_label,
                issued=issued,
                vlm_positive=(score > thr),
            )
            if cur_label is not None or hist_label is not None:
                rev, res, _ = purifier.purify_replay(replay, allow_soft_restore=False, queue_mode="reverse")
                revoked_tot += rev
                restored_tot += res

        start_idx = replay.position
        for i, (st, act_t, nst, _, _) in enumerate(trans):
            last = i == len(trans) - 1
            rew = float(issued if last else 0.0)
            done = bool(last and issued >= 1)
            trunc = bool(last and not done)
            replay.add(st, act_t, rew, nst, done, trunc)
        end_idx = replay.position - 1

        if purifier is not None:
            purifier.remember_trajectory(ep, start_idx, end_idx, feat, score > risk.threshold, cur_label, float(issued))

        traj_end_indices.append(end_idx)
        past_truth.append(truth)
        judge_correct += int(issued == truth)
        if kind != "oracle" and cur_label is None:
            auto_total += 1
            auto_correct += int(issued == truth)
        issued_tp += int(issued == 1 and truth == 1)
        issued_fp += int(issued == 1 and truth == 0)

        for _ in range(n_upd):
            if purifier is not None and purifier.reverse_stage_queue:
                learner.update_critic_only(batches)
            else:
                learner.update(batches)

        if ep in (20, 40, n_eps):
            ev = eval_held_out_task(task, evw, policy)
            eval_curve[str(ep)] = ev

    neg_tot = max(1, sum(1 - x for x in past_truth))
    rewards = np.array([float(replay.rewards[idx].item()) for idx in traj_end_indices])
    neg_vec = 1.0 - np.asarray(past_truth, dtype=np.float64)
    final_rfp = int((rewards >= 0.5) @ neg_vec)
    final_ev = eval_curve[str(n_eps)]
    train_full = int(sum(past_truth))

    dec_all = compute_query_decay(query_eps, n_eps, n_bins=5)
    dec_live = compute_query_decay(live_query_eps, n_eps, n_bins=5)
    h_rate = 1.0 if kind == "oracle" else (0.0 if kind == "raw_vlm" else float(queries / n_eps))

    return {
        "task": task,
        "seed": seed,
        "arm": arm,
        "early_stop_mode": "oracle",
        "episodes": n_eps,
        "updates_per_ep": n_upd,
        "final_eval": int(final_ev),
        "final_eval_rate": float(final_ev / 9.0),
        "eval_curve": eval_curve,
        "train_full": train_full,
        "judge_acc": float(judge_correct / n_eps),
        "auto_judge_acc": float(auto_correct / auto_total) if auto_total > 0 else None,
        "issued_fp": int(issued_fp),
        "issued_tp": int(issued_tp),
        "tp_recall": float(issued_tp / train_full) if train_full > 0 else None,
        "fn": int(train_full - issued_tp),
        "issued_fp_rate": float(issued_fp / neg_tot),
        "final_replay_fp": int(final_rfp),
        "revoked_total": int(revoked_tot),
        "restored_total": int(restored_tot),
        "queries": int(queries),
        "live_queries": int(live_queries),
        "hist_queries": int(hist_queries),
        "query_rate": float(queries / n_eps),
        "live_query_rate": float(live_queries / n_eps),
        "hist_query_rate": float(hist_queries / n_eps),
        "human_label_rate": h_rate,
        "query_eps": query_eps,
        "live_query_eps": live_query_eps,
        "query_ep_mean": float(np.mean(query_eps)) if query_eps else None,
        "query_ep_p90": float(np.quantile(query_eps, 0.90)) if query_eps else None,
        "last_query_ep": int(query_eps[-1]) if query_eps else None,
        "q_rate_t1": dec_all["q_rate_t1"],
        "q_rate_t2": dec_all["q_rate_t2"],
        "q_rate_t3": dec_all["q_rate_t3"],
        "live_q_rate_t1": dec_live["q_rate_t1"],
        "live_q_rate_t2": dec_live["q_rate_t2"],
        "live_q_rate_t3": dec_live["q_rate_t3"],
        "query_rate_bins": dec_all["query_rate_bins"],
        "live_query_rate_bins": dec_live["query_rate_bins"],
        "reused_ref": False,
    }


def aggregate_uncapped_summary(
    tasks: list[str],
    seeds: list[int],
    all_records: dict[str, dict],
    arms: tuple[str, ...] | list[str] = DEFAULT_ARMS,
) -> dict:
    """Aggregate per-task and 5-task overall statistics including 5-bin query decay curves."""
    metrics = (
        "final_eval_rate",
        "judge_acc",
        "auto_judge_acc",
        "issued_fp",
        "final_replay_fp",
        "tp_recall",
        "fn",
        "revoked_total",
        "queries",
        "live_queries",
        "hist_queries",
        "query_rate",
        "live_query_rate",
        "hist_query_rate",
        "human_label_rate",
        "query_ep_mean",
        "query_ep_p90",
        "last_query_ep",
        "q_rate_t1",
        "q_rate_t2",
        "q_rate_t3",
        "live_q_rate_t1",
        "live_q_rate_t2",
        "live_q_rate_t3",
        "train_full",
    )
    seed_set = {str(s) for s in seeds}
    per_task: dict[str, dict] = {}
    overall: dict[str, dict] = {}

    for arm in arms:
        ov_vals = {m: [] for m in metrics}
        ov_bins = []
        ov_lbins = []
        for task in tasks:
            per_task.setdefault(task, {})
            seed_map = all_records.get(task, {})
            rows = [seed_map[s][arm] for s in sorted(seed_map, key=int) if s in seed_set and arm in seed_map[s]]
            if not rows:
                continue
            d = {"runs": len(rows)}
            for m in metrics:
                vals = [float(r[m]) for r in rows if r.get(m) is not None]
                d[f"{m}_mean"] = float(np.mean(vals)) if vals else None
                d[f"{m}_std"] = float(np.std(vals)) if vals else None
                ov_vals[m].extend(vals)
            bins = np.asarray([r["query_rate_bins"] for r in rows], dtype=np.float64)
            lbins = np.asarray([r["live_query_rate_bins"] for r in rows], dtype=np.float64)
            d["query_rate_bins_mean"] = bins.mean(axis=0).tolist()
            d["query_rate_bins_std"] = bins.std(axis=0).tolist()
            d["live_query_rate_bins_mean"] = lbins.mean(axis=0).tolist()
            ov_bins.append(bins)
            ov_lbins.append(lbins)
            per_task[task][arm] = d

        ov = {"runs": len(ov_vals["final_eval_rate"])}
        for m in metrics:
            vals = ov_vals[m]
            ov[f"{m}_mean"] = float(np.mean(vals)) if vals else None
            ov[f"{m}_std"] = float(np.std(vals)) if vals else None
        if ov_bins:
            cat_b = np.concatenate(ov_bins, axis=0)
            cat_lb = np.concatenate(ov_lbins, axis=0)
            ov["query_rate_bins_mean"] = cat_b.mean(axis=0).tolist()
            ov["query_rate_bins_std"] = cat_b.std(axis=0).tolist()
            ov["live_query_rate_bins_mean"] = cat_lb.mean(axis=0).tolist()
        else:
            ov["query_rate_bins_mean"] = []
            ov["query_rate_bins_std"] = []
            ov["live_query_rate_bins_mean"] = []
        overall[arm] = ov

    return {"per_task": per_task, "overall_across_tasks": overall}


def _fmt(v: float | None, scale: float = 1.0, fmt: str = ".1f") -> str:
    return "-" if v is None else format(v * scale, fmt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=RESULTS_DIR / "unified_oracle_uncapped", nargs="?")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--arms", nargs="+", choices=DEFAULT_ARMS, default=list(DEFAULT_ARMS))
    parser.add_argument("--ood-lambda", type=float, default=4.0)
    parser.add_argument("--render-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict] = {}
    for task in args.tasks:
        p = args.output / f"{task}_results.json"
        records[task] = json.loads(p.read_text()) if (args.resume and p.is_file()) else {}
        refs = load_unified_oracle_refs(task, args.seeds)
        for s_key, rmap in refs.items():
            for arm, ref_rec in rmap.items():
                if arm in args.arms and arm not in records[task].get(s_key, {}):
                    records[task].setdefault(s_key, {})[arm] = ref_rec
        if refs:
            p.write_text(json.dumps(records[task], indent=2) + "\n")

    gpu_needed = any(
        arm not in records[t].get(str(s), {})
        for t in args.tasks
        for s in args.seeds
        for arm in args.arms
    )
    if gpu_needed:
        torch.set_num_threads(2)
        scorer = USBScorer(DEFAULT_MODEL, torch.device("cuda"))
        embed = DINOv2VideoFeatures(device="cuda", pool_mode="spatial")
        try:
            for task in args.tasks:
                instr = TASK_SPECS[task]["instruction"]
                with make_task_env(task, render_size=args.render_size) as ew, make_task_env(
                    task, render_size=args.render_size
                ) as evw:
                    for seed in args.seeds:
                        s_key = str(seed)
                        need_arms = [a for a in args.arms if a not in records[task].get(s_key, {})]
                        if not need_arms:
                            continue
                        demos, pos_clips = generate_task_demos(task, ew, seed)
                        need_vlm = any(a != "oracle" for a in need_arms)
                        anchor_scores = (
                            [score_task_video(scorer, clip, instr) for clip in pos_clips] if need_vlm else []
                        )
                        need_feats = any(a not in ("oracle", "raw_vlm") for a in need_arms)
                        anchor_feats = (
                            np.stack([embed(clip) for clip in pos_clips]) if need_feats else np.empty((0, 1))
                        )
                        for arm in need_arms:
                            t0 = time.perf_counter()
                            res = run_uncapped_arm(
                                task,
                                seed,
                                arm,
                                ew,
                                evw,
                                demos,
                                anchor_scores,
                                anchor_feats,
                                scorer if arm != "oracle" else None,
                                embed if arm not in ("oracle", "raw_vlm") else None,
                                ood_lambda=args.ood_lambda,
                            )
                            dt = time.perf_counter() - t0
                            records[task].setdefault(s_key, {})[arm] = res
                            (args.output / f"{task}_results.json").write_text(json.dumps(records[task], indent=2) + "\n")
                            print(
                                f"  [{arm:21s} {task:13s} seed={seed}] ({dt:4.1f}s) | "
                                f"task={res['final_eval']}/9 ({res['final_eval_rate']*100:5.1f}%) | "
                                f"judge={res['judge_acc']*100:5.1f}% auto={_fmt(res['auto_judge_acc'], 100.0, '5.1f')}% | "
                                f"issFP={res['issued_fp']:2d} rfp={res['final_replay_fp']:2d} FN={res['fn']:2d} | "
                                f"q={res['queries']:2d}/{res['episodes']} ({res['query_rate']*100:4.1f}%, l/h={res['live_queries']}/{res['hist_queries']}) "
                                f"decay=[{res['q_rate_t1']*100:4.0f}->{res['q_rate_t2']*100:4.0f}->{res['q_rate_t3']*100:4.0f}]%",
                                flush=True,
                            )
        finally:
            del scorer, embed
            torch.cuda.empty_cache()

    agg = aggregate_uncapped_summary(args.tasks, args.seeds, records, arms=args.arms)
    summary = {
        "tasks": args.tasks,
        "seeds": args.seeds,
        "arms": list(args.arms),
        "early_stop_mode": "oracle",
        **agg,
    }
    out_path = args.output / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Unified Oracle Early-Stop Uncapped Summary ({len(args.seeds)} Seeds) ===", flush=True)
    for task in args.tasks:
        for arm in args.arms:
            d = agg["per_task"].get(task, {}).get(arm)
            if not d:
                continue
            print(
                f"{task:13s} | {arm:21s} | task={_fmt(d['final_eval_rate_mean'], 100.0)}% | "
                f"judge={_fmt(d['judge_acc_mean'], 100.0)}% auto={_fmt(d['auto_judge_acc_mean'], 100.0)}% | "
                f"rfp={_fmt(d['final_replay_fp_mean'])} FN={_fmt(d['fn_mean'])} | "
                f"q={_fmt(d['queries_mean'])} (hRate={_fmt(d['human_label_rate_mean'], 100.0)}%, "
                f"qRate={_fmt(d['query_rate_mean'], 100.0)}%, decay=[{_fmt(d['q_rate_t1_mean'],100,'.0f')}->"
                f"{_fmt(d['q_rate_t2_mean'],100,'.0f')}->{_fmt(d['q_rate_t3_mean'],100,'.0f')}]%)",
                flush=True,
            )

    print("\n--- Overall Across Scenarios ---", flush=True)
    for arm in args.arms:
        d = agg["overall_across_tasks"].get(arm)
        if not d or not d.get("runs"):
            continue
        print(
            f"OVERALL (n={d['runs']:2d}) | {arm:21s} | task={_fmt(d['final_eval_rate_mean'], 100.0)}% | "
            f"judge={_fmt(d['judge_acc_mean'], 100.0)}% auto={_fmt(d['auto_judge_acc_mean'], 100.0)}% | "
            f"rfp={_fmt(d['final_replay_fp_mean'])} FN={_fmt(d['fn_mean'])} tpRec={_fmt(d['tp_recall_mean'], 100.0)}% | "
            f"q={_fmt(d['queries_mean'])} (hRate={_fmt(d['human_label_rate_mean'], 100.0)}%, "
            f"qRate={_fmt(d['query_rate_mean'], 100.0)}%, l/h={_fmt(d['live_queries_mean'])}/{_fmt(d['hist_queries_mean'])}, "
            f"decay=[{_fmt(d['q_rate_t1_mean'],100,'.0f')}->{_fmt(d['q_rate_t2_mean'],100,'.0f')}->{_fmt(d['q_rate_t3_mean'],100,'.0f')}]%)",
            flush=True,
        )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
