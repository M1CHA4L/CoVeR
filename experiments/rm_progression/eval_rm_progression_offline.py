"""Track reward-model accuracy progression across stream progress on all 13 RoboRewardBench tasks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
RB_DIR = EXP_DIR / "roborewardbench"
PPL_DIR = EXP_DIR / "ppl_ablation"
PASSIVE_DIR = EXP_DIR / "passive_feedback"
for d in (RB_DIR, PPL_DIR, PASSIVE_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from eval_offline_passive_logs import predict_arm_label, purify_replay_array  # noqa: E402
from eval_offline_ppl_all13 import _init_anchor_cov, compute_auroc, load_or_extract_logits  # noqa: E402
from eval_real_5tasks import ReplayArray, clf_metrics, conformal_purify, predict_conformal  # noqa: E402
from eval_real_all13 import ALL13_TASKS, extract_features_all13, prepare_all13  # noqa: E402
from pilot import grouped_split  # noqa: E402

from cover.ood_ppl import OODPerplexityGate  # noqa: E402
from cover.passive_log import generate_operator_log_stream  # noqa: E402
from cover.paths import RESULTS_DIR, ROBOREWARD_ALL13_CACHE  # noqa: E402

ARMS = (
    "raw_vlm",
    "cover_v3_active",
    "ood_ppl_fused_dyn",
    "cover_v3_passive",
    "cover_v3_preserve_passive",
)
PROGRESS_GRID = [round(0.1 * i, 1) for i in range(11)]


def eval_holdout_snapshot(
    arm: str,
    cov,
    F_mat: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    held: list[int],
    threshold: float,
    rep: ReplayArray,
    order: np.ndarray,
    seen: int,
    feedback_cum: int,
) -> dict:
    """Evaluate pure reward-model accuracy on fixed held-out set and current replay FP rate."""
    held_truth = labels[held]
    if arm == "raw_vlm":
        h_pred = np.array([scores[i] > threshold for i in held], dtype=bool)
        h_score = np.array([scores[i] for i in held], dtype=np.float64)
    elif arm == "cover_v3_preserve_passive":
        h_pred = np.array(
            [predict_arm_label(cov, F_mat[i], scores[i], threshold, arm=arm) for i in held],
            dtype=bool,
        )
        h_score = np.array(
            [cov.head.predict(F_mat[i])[0] if cov.head.alphas is not None else scores[i] for i in held],
            dtype=np.float64,
        )
    else:
        h_pred = np.array([predict_conformal(cov, F_mat[i], scores[i], threshold) for i in held], dtype=bool)
        h_score = np.array(
            [cov.head.predict(F_mat[i])[0] if cov.head.alphas is not None else scores[i] for i in held],
            dtype=np.float64,
        )

    m = clf_metrics(h_pred, held_truth)
    neg_held = int((~held_truth).sum())
    pos_held = int(held_truth.sum())
    auroc = compute_auroc(h_score, held_truth)

    if seen > 0:
        seen_neg = ~labels[order[:seen]]
        n_seen_neg = int(seen_neg.sum())
        rep_fp_rate = float(np.count_nonzero((rep.rewards[:seen] >= 0.5) & seen_neg) / n_seen_neg) if n_seen_neg > 0 else None
    else:
        rep_fp_rate = None

    return {
        "holdout_acc": float(m["acc"]),
        "holdout_f1": float(m["f1"]),
        "holdout_fp_rate": float(m["fp"] / neg_held) if neg_held > 0 else None,
        "holdout_tp_recall": float(m["tp"] / pos_held) if pos_held > 0 else None,
        "holdout_auroc": auroc,
        "feedback_cum": int(feedback_cum),
        "replay_fp_rate": rep_fp_rate,
    }


def run_stream_progression(
    arm: str,
    *,
    F_mat: np.ndarray,
    scores: np.ndarray,
    z_diff: np.ndarray,
    labels: np.ndarray,
    anchors: list[int],
    order: np.ndarray,
    held: list[int],
    threshold: float,
    budget: int,
    events_by_step: dict[int, list],
    seed: int,
) -> list[dict]:
    """Run one stream arm and record fixed-holdout snapshots at normalized progress points."""
    n_stream = len(order)
    rep = ReplayArray(n_stream)
    cov = None if arm == "raw_vlm" else _init_anchor_cov(F_mat, anchors, seed=seed)
    rng = np.random.default_rng(seed + 1009)
    hist_interval = max(2, n_stream // max(1, budget // 2))

    gate = None
    if arm == "ood_ppl_fused_dyn":
        gate = OODPerplexityGate(
            ood_lambda=4.0,
            tau_init=1.65,
            target_rate=float(budget) / max(1, n_stream),
            use_ood=True,
            use_relevance_gate=True,
            fuse_head=True,
            dynamic_tau=True,
        )

    grid_steps = {int(round(p * n_stream)): p for p in PROGRESS_GRID}
    # Handle edge case where two grid points round to the same step index
    step_to_ps: dict[int, list[float]] = defaultdict(list)
    for p in PROGRESS_GRID:
        step_to_ps[int(round(p * n_stream))].append(p)
    del grid_steps

    feedback_cum = 0
    snapshots: dict[float, dict] = {}

    if 0 in step_to_ps:
        snap0 = eval_holdout_snapshot(arm, cov, F_mat, scores, labels, held, threshold, rep, order, 0, feedback_cum)
        for p in step_to_ps[0]:
            snapshots[p] = {"progress": p, **snap0}

    for t, idx in enumerate(order):
        step = t + 1
        if arm == "raw_vlm":
            pr = int(scores[idx] > threshold)
            rep.rewards[t] = float(pr)
        elif arm == "cover_v3_active":
            pr, prob, _ = cov.propose(F_mat[idx], scores[idx], threshold)
            conf = None
            want_cur = prob >= 0.99 or (pr == 1 and rng.random() < prob)
            if feedback_cum < budget and want_cur:
                feedback_cum += 1
                conf = int(labels[idx])
                cov.add_label(F_mat[idx], conf, hard=(pr != conf))
                pr = conf
                conformal_purify(cov, rep)
            elif feedback_cum < budget and (t % hist_interval == 0):
                cand = cov.history_candidate(rep)
                if cand is not None:
                    feedback_cum += 1
                    cov.confirm_history(cand, int(labels[order[cand.index]]))
                    conformal_purify(cov, rep)
            rep.rewards[t] = float(pr)
            cov.remember(t, F_mat[idx], bool(scores[idx] > threshold), conf)
        elif arm == "ood_ppl_fused_dyn":
            gres = gate.evaluate(cov, F_mat[idx], float(scores[idx]), threshold, float(z_diff[idx]))
            pr = gres["prov"]
            if (not gres["want_query"]) and (not gres["relevant"]) and cov.head.alphas is not None and cov.n_neg >= 3:
                pr = int(predict_conformal(cov, F_mat[idx], scores[idx], threshold))
            conf = None
            did_query = False
            if feedback_cum < budget and gres["want_query"]:
                feedback_cum += 1
                conf = int(labels[idx])
                cov.add_label(F_mat[idx], conf, hard=(pr != conf))
                pr = conf
                did_query = True
                conformal_purify(cov, rep)
            elif feedback_cum < budget and (t % hist_interval == 0):
                cand = cov.history_candidate(rep)
                if cand is not None:
                    feedback_cum += 1
                    did_query = True
                    cov.confirm_history(cand, int(labels[order[cand.index]]))
                    conformal_purify(cov, rep)
            gate.observe_step(did_query)
            rep.rewards[t] = float(pr)
            cov.remember(t, F_mat[idx], bool(scores[idx] > threshold), conf)
        elif arm in ("cover_v3_passive", "cover_v3_preserve_passive"):
            pr = int(predict_arm_label(cov, F_mat[idx], scores[idx], threshold, arm=arm))
            rep.rewards[t] = float(pr)
            cov.remember(t, F_mat[idx], bool(scores[idx] > threshold), None)
            arrivals = events_by_step.get(step, [])
            if arrivals:
                for ev in arrivals:
                    r_idx = ev.target_ep_id - 1
                    was_pos = float(rep.rewards[r_idx]) >= 0.5
                    term = cov.terminals[r_idx]
                    term.confirmed_label = ev.label
                    cov.add_label(term.feature, ev.label, hard=(was_pos != bool(ev.label)))
                    feedback_cum += 1
                purify_replay_array(cov, rep, preserve_positive_consensus=(arm == "cover_v3_preserve_passive"))
        else:
            raise ValueError(arm)

        if step in step_to_ps:
            snap = eval_holdout_snapshot(arm, cov, F_mat, scores, labels, held, threshold, rep, order, step, feedback_cum)
            for p in step_to_ps[step]:
                snapshots[p] = {"progress": p, **snap}

    return [snapshots[p] for p in PROGRESS_GRID]


def evaluate_progression(
    rows: list[dict],
    feat_data: dict,
    logit_data: dict,
    backbones: tuple[str, ...],
    seeds: list[int],
    budget: int,
) -> dict:
    labels = np.array([r["reward"] == 5 for r in rows])
    scores = feat_data["scores"]
    z_diff = logit_data["z_diff"]

    grouped: dict[tuple[str, str, float], list[dict]] = defaultdict(list)
    for bb in backbones:
        F_mat = feat_data[bb]
        for t_idx, src in enumerate(sorted(ALL13_TASKS)):
            indices = [i for i, r in enumerate(rows) if r["source"] == src]
            anchors, stream, held = grouped_split(rows, indices)
            threshold = float(np.nextafter(scores[anchors].min(), -np.inf))

            for seed in seeds:
                rng = np.random.default_rng(seed)
                order = rng.permutation(stream)
                truth_stream = [int(labels[idx]) for idx in order]
                events = generate_operator_log_stream(
                    truth_stream,
                    mode="intervention_biased",
                    rate=0.25,
                    pos_rate=0.10,
                    delay_min=1,
                    delay_max=5,
                    seed=seed * 1009 + t_idx * 37 + 1,
                )
                by_step: dict[int, list] = defaultdict(list)
                for ev in events:
                    if 1 <= ev.arrive_step <= len(order):
                        by_step[ev.arrive_step].append(ev)

                for arm in ARMS:
                    snaps = run_stream_progression(
                        arm,
                        F_mat=F_mat,
                        scores=scores,
                        z_diff=z_diff,
                        labels=labels,
                        anchors=anchors,
                        order=order,
                        held=held,
                        threshold=threshold,
                        budget=budget,
                        events_by_step=by_step,
                        seed=seed,
                    )
                    for s in snaps:
                        grouped[(bb, arm, s["progress"])].append(s)

    metrics = ("holdout_acc", "holdout_f1", "holdout_fp_rate", "holdout_tp_recall", "holdout_auroc", "feedback_cum", "replay_fp_rate")
    curves: dict[str, dict[str, list[dict]]] = {}
    for bb in backbones:
        curves[bb] = {}
        for arm in ARMS:
            pts = []
            for p in PROGRESS_GRID:
                grp = grouped[(bb, arm, p)]
                row = {"progress": p, "runs": len(grp)}
                for m in metrics:
                    vals = [float(x[m]) for x in grp if x.get(m) is not None]
                    row[f"{m}_mean"] = float(np.mean(vals)) if vals else None
                    row[f"{m}_std"] = float(np.std(vals)) if vals else None
                pts.append(row)
            curves[bb][arm] = pts
    return curves


def _fmt(v: float | None, scale: float = 1.0, fmt: str = ".3f") -> str:
    return "-" if v is None else format(v * scale, fmt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=RESULTS_DIR / "reward_model_progression", nargs="?")
    parser.add_argument("--backbones", nargs="+", default=["dinov2", "qwen_vl"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(19, 29)))
    parser.add_argument("--budget", type=int, default=16)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    rows = prepare_all13(ROBOREWARD_ALL13_CACHE)
    feat_data = extract_features_all13(ROBOREWARD_ALL13_CACHE, rows)
    logit_data = load_or_extract_logits(RESULTS_DIR / "ppl_ablation", rows, feat_data)

    curves = evaluate_progression(rows, feat_data, logit_data, tuple(args.backbones), args.seeds, args.budget)
    out = {
        "total_videos": len(rows),
        "num_tasks": len(ALL13_TASKS),
        "backbones": args.backbones,
        "seeds": args.seeds,
        "budget": args.budget,
        "progress_grid": PROGRESS_GRID,
        "arms": list(ARMS),
        "curves": curves,
    }
    out_path = args.output / "offline_all13_progression.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    milestones = {0.0, 0.2, 0.5, 0.8, 1.0}
    print("\n=== Offline All-13 Reward-Model Progression (Held-Out Set) ===", flush=True)
    for bb in args.backbones:
        print(f"\n[Backbone: {bb}]", flush=True)
        for arm in ARMS:
            pts = [pt for pt in curves[bb][arm] if pt["progress"] in milestones]
            seg = " -> ".join(
                f"{int(pt['progress']*100):3d}%:acc={_fmt(pt['holdout_acc_mean'],100,'.1f')}%/"
                f"F1={_fmt(pt['holdout_f1_mean'],1,'.3f')}/"
                f"FPR={_fmt(pt['holdout_fp_rate_mean'],100,'.1f')}%/"
                f"AUC={_fmt(pt['holdout_auroc_mean'],1,'.3f')}(fb={_fmt(pt['feedback_cum_mean'],1,'.1f')})"
                for pt in pts
            )
            print(f"  {arm:26s} | {seg}", flush=True)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
