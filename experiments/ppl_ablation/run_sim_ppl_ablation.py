"""Closed-loop MuJoCo ablation of OOD-inflated VLM perplexity for HiL-SERL + CoVeR."""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parents[1]
MULTITASK_DIR = EXP_DIR / "multitask_sim"
if str(MULTITASK_DIR) not in sys.path:
    sys.path.insert(0, str(MULTITASK_DIR))

from lerobot.rl.buffer import ReplayBuffer  # noqa: E402

from cover.conformal_purify import ConformalPurifier  # noqa: E402
from cover.envs import TASK_SPECS, make_task_env  # noqa: E402
from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.ood_ppl import OODPerplexityGate, extract_vlm_logits  # noqa: E402
from cover.paths import MODEL_PATH as DEFAULT_MODEL, MULTITASK_SIM_CACHE as SIM_REF_DIR, PPL_ABLATION_CACHE  # noqa: E402
from cover.risk_verify import OnlineFalsePositiveRisk  # noqa: E402
from cover.rl_sac import OBS_KEY, new_sac_learner as new_learner  # noqa: E402
from cover.usb_perception import USBScorer  # noqa: E402
from cover.visual_features import DINOv2VideoFeatures  # noqa: E402
from run_multitask_benchmark import (  # noqa: E402
    eval_held_out_task,
    generate_task_demos,
    make_schedule,
    rollout_episode,
    score_task_video,
)

DEFAULT_TASKS = ["usb_insertion", "pick_cube", "place_in_bin"]
DEFAULT_SEEDS = [19, 23, 29, 31, 37]
PPL_ARMS = ("raw_vlm_ppl", "ood_ppl", "ood_ppl_gated_dyn", "ood_ppl_fused_dyn")
ALL_PPL_ARMS = (*PPL_ARMS, "ood_ppl_fused_dyn_budget")
ALL_SUMMARY_ARMS = ("oracle", "raw_vlm", "cover_v3", *ALL_PPL_ARMS)


def make_gate_and_policy(arm: str, n_eps: int, max_queries: int, ood_lambda: float, tau_init: float):
    """Build OODPerplexityGate plus capping/history flags for a closed-loop ablation arm."""
    if arm == "raw_vlm_ppl":
        gate = OODPerplexityGate(
            ood_lambda=ood_lambda, tau_init=tau_init, use_ood=False, use_relevance_gate=False, fuse_head=False, dynamic_tau=False
        )
        return gate, True, n_eps
    if arm == "ood_ppl":
        gate = OODPerplexityGate(
            ood_lambda=ood_lambda, tau_init=tau_init, use_ood=True, use_relevance_gate=False, fuse_head=False, dynamic_tau=False
        )
        return gate, True, n_eps
    if arm == "ood_ppl_gated_dyn":
        gate = OODPerplexityGate(
            ood_lambda=ood_lambda,
            tau_init=tau_init,
            target_rate=float(max_queries) / float(n_eps),
            use_ood=True,
            use_relevance_gate=True,
            fuse_head=False,
            dynamic_tau=True,
        )
        return gate, False, int(round(1.15 * max_queries))
    if arm == "ood_ppl_fused_dyn":
        gate = OODPerplexityGate(
            ood_lambda=ood_lambda,
            tau_init=tau_init,
            target_rate=float(max_queries) / float(n_eps),
            use_ood=True,
            use_relevance_gate=True,
            fuse_head=True,
            dynamic_tau=True,
        )
        return gate, False, int(round(1.15 * max_queries))
    if arm == "ood_ppl_fused_dyn_budget":
        gate = OODPerplexityGate(
            ood_lambda=ood_lambda,
            tau_init=tau_init,
            target_rate=float(max_queries) / float(n_eps),
            use_ood=True,
            use_relevance_gate=True,
            fuse_head=True,
            dynamic_tau=True,
        )
        return gate, False, int(max_queries)
    raise ValueError(f"Unknown PPL arm: {arm}")


def run_single_ppl_arm(
    task: str,
    seed: int,
    arm: str,
    ew,
    evw,
    demos: list[tuple],
    anchor_scores: list[float],
    anchor_feats: np.ndarray,
    scorer: USBScorer,
    embed: DINOv2VideoFeatures,
    *,
    max_queries: int = 20,
    ood_lambda: float = 4.0,
    tau_init: float = 1.65,
) -> dict:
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
    gate, is_capped, hist_cap = make_gate_and_policy(arm, n_eps, max_queries, ood_lambda, tau_init)
    unified_budget = arm == "ood_ppl_fused_dyn_budget"

    traj_end_indices, past_truth = [], []
    judge_correct = auto_correct = auto_total = issued_fp = issued_tp = 0
    queries = live_queries = hist_queries = revoked_tot = restored_tot = 0
    fg_ms_all: list[float] = []
    q_hist: list[float] = []
    query_eps: list[int] = []
    ppl_raw_tp: list[float] = []
    ppl_raw_fp: list[float] = []
    ppl_eff_q: list[float] = []
    ppl_eff_skip: list[float] = []
    eval_curve = {}

    for ep in range(1, n_eps + 1):
        trans, info, video, fg_ms = rollout_episode(
            task, ew, sched[ep - 1], policy, mode="stochastic", early_stop="fast_head", embed=embed, verifier=verifier, capture=True
        )
        fg_ms_all.extend(fg_ms)
        truth = int(info["is_success"])

        with torch.random.fork_rng(devices=[]):
            vlm_res = extract_vlm_logits(scorer, video, spec["instruction"])
            feat = embed(video)
        score = vlm_res["score"]
        z_diff = vlm_res["z_diff"]

        with torch.no_grad():
            q_term = float(learner._critic_forward(trans[-1][0], trans[-1][1], use_target=True).min(dim=0).values.item())
        critic_high = (not is_capped) and (len(q_hist) >= 10) and (q_term > max(0.35, float(np.quantile(q_hist, 0.80))))
        q_hist.append(q_term)

        thr = risk.threshold
        gres = gate.evaluate(verifier, feat, score, thr, z_diff, critic_high=critic_high)
        prov = gres["prov"]

        cur_label = hist_label = None
        if is_capped:
            live_cap = max(1, max_queries - (3 if ep <= 32 else 0))
            can_live = queries < live_cap
            can_hist = queries < max_queries
        elif unified_budget:
            can_live = queries < max_queries
            can_hist = queries < hist_cap
        else:
            can_live = True
            can_hist = queries < hist_cap

        if can_live and gres["want_query"]:
            cur_label = truth
            queries += 1
            live_queries += 1
            query_eps.append(ep)
            verifier.add_label(feat, cur_label, hard=(prov != cur_label))
        elif (ep - 1) % 8 == 0 and can_hist and (is_capped or not gres["want_query"]):
            rec = purifier.select_value_aware_history(replay, learner, obs_key=OBS_KEY)
            if rec is not None:
                hist_label = past_truth[rec.ep_id - 1]
                queries += 1
                hist_queries += 1
                query_eps.append(ep)
                purifier.confirm_history_trajectory(rec, hist_label)

        did_query = (cur_label is not None) or (hist_label is not None)
        gate.observe_step(did_query)

        if cur_label is not None:
            ppl_eff_q.append(gres["ppl_eff"])
        else:
            ppl_eff_skip.append(gres["ppl_eff"])

        if score > thr:
            if truth == 1:
                ppl_raw_tp.append(gres["ppl_raw"])
            else:
                ppl_raw_fp.append(gres["ppl_raw"])

        if cur_label is not None:
            issued = cur_label
        elif is_capped and queries >= max_queries and verifier.head.alphas is not None and verifier.n_neg >= 3:
            mean, std, nov = verifier.head.predict(feat)
            issued = int(
                (mean - verifier.lcb_beta * std) > purifier.conformal_threshold()
                and nov <= verifier.effective_novelty_threshold()
            )
        else:
            issued = prov

        risk.observe(accepted=prov, probability=(1.0 if gres["want_query"] else 0.0), label=cur_label, issued=issued, vlm_positive=(score > thr))
        if did_query:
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

        purifier.remember_trajectory(ep, start_idx, end_idx, feat, score > risk.threshold, cur_label, float(issued))
        traj_end_indices.append(end_idx)
        past_truth.append(truth)

        judge_correct += int(issued == truth)
        if cur_label is None:
            auto_total += 1
            auto_correct += int(issued == truth)
        issued_tp += int(issued == 1 and truth == 1)
        issued_fp += int(issued == 1 and truth == 0)

        for _ in range(n_upd):
            if purifier.reverse_stage_queue:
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
    assert (not unified_budget) or queries <= max_queries, f"Budget overshoot on {arm}: {queries} > {max_queries}"

    return {
        "task": task,
        "seed": seed,
        "arm": arm,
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
        "query_ep_mean": float(np.mean(query_eps)) if query_eps else None,
        "query_ep_p90": float(np.quantile(query_eps, 0.90)) if query_eps else None,
        "last_query_ep": int(query_eps[-1]) if query_eps else None,
        "mean_ppl_raw_tp": float(np.mean(ppl_raw_tp)) if ppl_raw_tp else None,
        "mean_ppl_raw_fp": float(np.mean(ppl_raw_fp)) if ppl_raw_fp else None,
        "mean_ppl_eff_q": float(np.mean(ppl_eff_q)) if ppl_eff_q else None,
        "mean_ppl_eff_skip": float(np.mean(ppl_eff_skip)) if ppl_eff_skip else None,
        "final_tau": float(gate.tau),
        "final_theta": float(gate.theta),
        "fg_step_check_mean_ms": float(np.mean(fg_ms_all)) if fg_ms_all else None,
    }


def load_ref_records(task: str, seeds: list[int]) -> dict[str, dict]:
    """Read matching baseline arms (oracle / raw_vlm / cover_v3) from multitask-sim cache without modifying it."""
    p = SIM_REF_DIR / f"{task}_results.json"
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text())
    out = {}
    for s in seeds:
        s_key = str(s)
        if s_key not in raw:
            continue
        out[s_key] = {}
        for arm in ("oracle", "raw_vlm", "cover_v3"):
            if arm in raw[s_key]:
                rec = dict(raw[s_key][arm])
                rec["fn"] = int(rec["train_full"] - rec["issued_tp"])
                rec["tp_recall"] = float(rec["issued_tp"] / rec["train_full"]) if rec.get("train_full", 0) > 0 else None
                rec.setdefault("auto_judge_acc", rec["judge_acc"] if arm == "raw_vlm" else None)
                rec.setdefault("live_queries", None)
                rec.setdefault("hist_queries", None)
                rec.setdefault("query_ep_mean", None)
                rec.setdefault("query_ep_p90", None)
                rec.setdefault("last_query_ep", None)
                out[s_key][arm] = rec
    return out


def aggregate_sim_summary(tasks: list[str], seeds: list[int], all_records: dict[str, dict]) -> dict:
    per_task = {}
    overall = {}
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
        "query_ep_mean",
        "query_ep_p90",
        "last_query_ep",
        "train_full",
        "mean_ppl_raw_tp",
        "mean_ppl_raw_fp",
        "mean_ppl_eff_q",
        "mean_ppl_eff_skip",
        "final_tau",
        "final_theta",
        "fg_step_check_mean_ms",
    )
    seed_set = {str(s) for s in seeds}

    for arm in ALL_SUMMARY_ARMS:
        ov_vals = {m: [] for m in metrics}
        ov_q_ints = []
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
            q_ints = [int(r["queries"]) for r in rows if r.get("queries") is not None]
            d["queries_max"] = int(max(q_ints)) if q_ints else None
            ov_q_ints.extend(q_ints)
            per_task[task][arm] = d

        ov = {"runs": len(ov_vals["final_eval_rate"])}
        for m in metrics:
            vals = ov_vals[m]
            ov[f"{m}_mean"] = float(np.mean(vals)) if vals else None
            ov[f"{m}_std"] = float(np.std(vals)) if vals else None
        ov["queries_max"] = int(max(ov_q_ints)) if ov_q_ints else None
        overall[arm] = ov
    return {"per_task": per_task, "overall_across_tasks": overall}


def _fmt(v: float | None, scale: float = 1.0, fmt: str = ".1f") -> str:
    return "-" if v is None else format(v * scale, fmt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=PPL_ABLATION_CACHE, nargs="?")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ALL_PPL_ARMS, default=list(PPL_ARMS))
    parser.add_argument("--max-queries", type=int, default=20)
    parser.add_argument("--ood-lambda", type=float, default=4.0)
    parser.add_argument("--tau", type=float, default=1.65)
    parser.add_argument("--render-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    ppl_records: dict[str, dict] = {}
    for task in args.tasks:
        p = args.output / f"{task}_results.json"
        if args.resume and p.is_file():
            ppl_records[task] = json.loads(p.read_text())
        else:
            ppl_records[task] = {}

    gpu_needed = any(
        arm not in ppl_records[t].get(str(s), {})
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
                        need_arms = [a for a in args.arms if a not in ppl_records[task].get(s_key, {})]
                        if not need_arms:
                            continue
                        demos, pos_clips = generate_task_demos(task, ew, seed)
                        anchor_scores = [score_task_video(scorer, clip, instr) for clip in pos_clips]
                        anchor_feats = np.stack([embed(clip) for clip in pos_clips])
                        for arm in need_arms:
                            t0 = time.perf_counter()
                            res = run_single_ppl_arm(
                                task,
                                seed,
                                arm,
                                ew,
                                evw,
                                demos,
                                anchor_scores,
                                anchor_feats,
                                scorer,
                                embed,
                                max_queries=args.max_queries,
                                ood_lambda=args.ood_lambda,
                                tau_init=args.tau,
                            )
                            dt = time.perf_counter() - t0
                            ppl_records[task].setdefault(s_key, {})[arm] = res
                            (args.output / f"{task}_results.json").write_text(json.dumps(ppl_records[task], indent=2) + "\n")
                            print(
                                f"  [{arm:24s} {task:13s} seed={seed}] ({dt:4.1f}s) | "
                                f"task={res['final_eval']}/9 ({res['final_eval_rate']*100:5.1f}%) | "
                                f"judge={res['judge_acc']*100:5.1f}% auto={_fmt(res['auto_judge_acc'], 100.0, '5.1f')}% | "
                                f"issFP={res['issued_fp']:2d} rfp={res['final_replay_fp']:2d} FN={res['fn']:2d} "
                                f"q={res['queries']:2d}({res['live_queries']}/{res['hist_queries']}) "
                                f"epMean={_fmt(res['query_ep_mean'], 1.0, '4.1f')} lastQ={res['last_query_ep']} tau={res['final_tau']:.4f}",
                                flush=True,
                            )
        finally:
            del scorer, embed
            torch.cuda.empty_cache()

    merged = {}
    for task in args.tasks:
        merged[task] = load_ref_records(task, args.seeds)
        for s_key, arms_map in ppl_records[task].items():
            merged[task].setdefault(s_key, {}).update(arms_map)

    agg = aggregate_sim_summary(args.tasks, args.seeds, merged)
    summary = {"tasks": args.tasks, "seeds": args.seeds, **agg}
    out_path = args.output / "sim_ppl_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Closed-Loop MuJoCo Perplexity Ablation Summary ===", flush=True)
    for task in args.tasks:
        for arm in ALL_SUMMARY_ARMS:
            d = agg["per_task"].get(task, {}).get(arm)
            if not d:
                continue
            print(
                f"{task:13s} | {arm:24s} | task={_fmt(d['final_eval_rate_mean'], 100.0)}% | "
                f"judge={_fmt(d['judge_acc_mean'], 100.0)}% auto={_fmt(d['auto_judge_acc_mean'], 100.0)}% | "
                f"issFP={_fmt(d['issued_fp_mean'])} rfp={_fmt(d['final_replay_fp_mean'])} FN={_fmt(d['fn_mean'])} "
                f"q={_fmt(d['queries_mean'])}(max={d['queries_max']}, l/h={_fmt(d['live_queries_mean'])}/{_fmt(d['hist_queries_mean'])}) "
                f"epMean={_fmt(d['query_ep_mean_mean'])}",
                flush=True,
            )

    print("\n--- Overall Across Scenarios ---", flush=True)
    for arm, d in agg["overall_across_tasks"].items():
        if not d.get("runs"):
            continue
        print(
            f"OVERALL (n={d['runs']:2d}) | {arm:24s} | task={_fmt(d['final_eval_rate_mean'], 100.0)}% | "
            f"judge={_fmt(d['judge_acc_mean'], 100.0)}% auto={_fmt(d['auto_judge_acc_mean'], 100.0)}% | "
            f"issFP={_fmt(d['issued_fp_mean'])} rfp={_fmt(d['final_replay_fp_mean'])} FN={_fmt(d['fn_mean'])} "
            f"q={_fmt(d['queries_mean'])}(max={d['queries_max']}, l/h={_fmt(d['live_queries_mean'])}/{_fmt(d['hist_queries_mean'])}) "
            f"epMean={_fmt(d['query_ep_mean_mean'])}",
            flush=True,
        )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
