"""Offline evaluation of popup-free passive operator-log feedback across all 13 RoboRewardBench tasks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RB_DIR = SCRIPT_DIR.parent / "roborewardbench"
if str(RB_DIR) not in sys.path:
    sys.path.insert(0, str(RB_DIR))

from eval_real_5tasks import (  # noqa: E402
    ReplayArray,
    clf_metrics,
    conformal_threshold,
    predict_conformal,
)
from eval_real_all13 import ALL13_TASKS, extract_features_all13, prepare_all13  # noqa: E402
from pilot import grouped_split  # noqa: E402

from cover.online_head_verify import DualSpeedCoVeR  # noqa: E402
from cover.passive_log import FPDetectionTracker, generate_operator_log_stream  # noqa: E402
from cover.paths import RESULTS_DIR, ROBOREWARD_ALL13_CACHE  # noqa: E402
from cover.risk_verify import OnlineFalsePositiveRisk  # noqa: E402

SCENARIOS = {
    "intervention_d0_r25": {"mode": "intervention_biased", "rate": 0.25, "pos_rate": 0.10, "delay_min": 0, "delay_max": 0},
    "intervention_d3_r25": {"mode": "intervention_biased", "rate": 0.25, "pos_rate": 0.10, "delay_min": 1, "delay_max": 5},
    "uniform_qc_d3_r20": {"mode": "uniform_qc", "rate": 0.20, "delay_min": 1, "delay_max": 5},
    "delayed_batch_w8_r25": {"mode": "delayed_batch", "rate": 0.25, "batch_interval": 8, "delay_min": 0, "delay_max": 0},
}

ARMS = (
    "raw_vlm",
    "log_direct_only",
    "vlm_threshold_only",
    "cover_online_head",
    "cover_v3_passive",
    "cover_v3_preserve_passive",
)


def purify_replay_array(head: DualSpeedCoVeR, replay: ReplayArray, *, preserve_positive_consensus: bool) -> None:
    """Conformal purification on ReplayArray with optional TP-preserving positive consensus."""
    q_conf = conformal_threshold(head)
    nov_thr = head.effective_novelty_threshold()
    for term in head.terminals.values():
        old = float(replay.rewards[term.index])
        if term.confirmed_label is not None:
            new_r = float(term.confirmed_label)
        elif head.head.alphas is None:
            continue
        else:
            mean, std, nov = head.head.predict(term.feature)
            pess = mean - head.lcb_beta * std
            if preserve_positive_consensus:
                consensus_keep = (
                    term.vlm_positive
                    and (mean > max(q_conf, 0.15))
                    and ((mean - 0.5 * std) > 0.0)
                    and (nov <= 1.35 * nov_thr)
                )
                new_r = old if ((nov <= nov_thr and pess > q_conf) or consensus_keep) else 0.0
            else:
                new_r = 0.0 if (nov > nov_thr or pess <= q_conf) else old
        if abs(old - new_r) > 1e-6:
            replay.rewards[term.index] = new_r


def predict_arm_label(
    cov: DualSpeedCoVeR,
    feat: np.ndarray,
    score: float,
    threshold: float,
    *,
    arm: str,
) -> bool:
    """Predict binary reward for a feature/score under the specified CoVeR arm."""
    if arm == "cover_online_head":
        if cov.head.alphas is None or cov.n_neg < cov.min_neg:
            return bool(cov.propose(feat, score, threshold)[0])
        return bool(cov.head.predict(feat)[0] > 0.0)
    if arm == "cover_v3_passive":
        return bool(predict_conformal(cov, feat, score, threshold))
    if arm == "cover_v3_preserve_passive":
        if cov.head.alphas is None or cov.n_neg < 3:
            return bool(cov.propose(feat, score, threshold)[0])
        q_conf = conformal_threshold(cov)
        nov_thr = cov.effective_novelty_threshold()
        mean, std, nov = cov.head.predict(feat)
        strict_pos = (mean - cov.lcb_beta * std) > q_conf and nov <= nov_thr
        consensus_pos = (
            (cov.n_neg >= 5)
            and (score > threshold)
            and (mean > max(q_conf, 0.15))
            and ((mean - 0.5 * std) > 0.0)
            and (nov <= 1.35 * nov_thr)
        )
        return bool(strict_pos or consensus_pos)
    raise ValueError(arm)


def run_single_episode_stream(
    arm: str,
    order: np.ndarray,
    held: list[int],
    anchors_feat: np.ndarray,
    radius: float,
    threshold: float,
    scores: np.ndarray,
    F_mat: np.ndarray,
    labels: np.ndarray,
    events_by_step: dict[int, list],
    seed: int,
) -> dict:
    """Run one offline stream under a shared operator-log event batch (zero active popups)."""
    n_stream = len(order)
    rep = ReplayArray(n_stream)
    tracker = FPDetectionTracker()

    cov = None
    risk = None
    if arm == "vlm_threshold_only":
        risk = OnlineFalsePositiveRisk(threshold, target=0.05, step=0.1, audit_floor=0.10, fn_step=0.10)
    elif arm in ("cover_online_head", "cover_v3_passive", "cover_v3_preserve_passive"):
        cov = DualSpeedCoVeR(radius, 0.1, seed=seed)
        for a_vec in anchors_feat:
            cov.add_label(a_vec, 1)

    for t, idx in enumerate(order):
        ep_id = t + 1
        step = ep_id
        truth = int(labels[idx])
        if arm in ("raw_vlm", "log_direct_only"):
            pr = int(scores[idx] > threshold)
        elif arm == "vlm_threshold_only":
            pr = int(scores[idx] > risk.threshold)
        else:
            pr = int(predict_arm_label(cov, F_mat[idx], scores[idx], threshold, arm=arm))

        rep.rewards[t] = float(pr)
        if cov is not None:
            cov.remember(t, F_mat[idx], bool(scores[idx] > threshold), None)
        tracker.record_issue(ep_id, step, truth, float(pr))

        arrivals = events_by_step.get(step, [])
        if arrivals and arm != "raw_vlm":
            before = rep.rewards[: ep_id].copy()
            direct_eps = {ev.target_ep_id for ev in arrivals}
            for ev in arrivals:
                tracker.record_log_arrival(step, ev.target_ep_id, ev.label)
                r_idx = ev.target_ep_id - 1
                was_pos = float(before[r_idx]) >= 0.5
                if arm in ("log_direct_only", "vlm_threshold_only"):
                    rep.rewards[r_idx] = float(ev.label)
                    if risk is not None:
                        v_pos = bool(scores[order[r_idx]] > risk.threshold)
                        risk.observe(
                            accepted=v_pos,
                            probability=1.0,
                            label=ev.label,
                            issued=int(was_pos),
                            vlm_positive=v_pos,
                        )
                else:
                    term = cov.terminals[r_idx]
                    term.confirmed_label = ev.label
                    cov.add_label(term.feature, ev.label, hard=(was_pos != bool(ev.label)))

            if arm == "cover_online_head":
                cov.relabel(rep)
            elif arm == "cover_v3_passive":
                purify_replay_array(cov, rep, preserve_positive_consensus=False)
            elif arm == "cover_v3_preserve_passive":
                purify_replay_array(cov, rep, preserve_positive_consensus=True)

            rev_eps = [j + 1 for j in range(ep_id) if before[j] >= 0.5 and rep.rewards[j] < 0.5]
            res_eps = [j + 1 for j in range(ep_id) if before[j] < 0.5 and rep.rewards[j] >= 0.5]
            if rev_eps:
                tracker.record_revocations(step, rev_eps, direct_ep_ids=direct_eps)
            if res_eps:
                tracker.record_restorations(step, res_eps)

    if arm in ("raw_vlm", "log_direct_only"):
        h_pred = np.array([scores[i] > threshold for i in held], dtype=bool)
    elif arm == "vlm_threshold_only":
        h_pred = np.array([scores[i] > risk.threshold for i in held], dtype=bool)
    else:
        h_pred = np.array([predict_arm_label(cov, F_mat[i], scores[i], threshold, arm=arm) for i in held], dtype=bool)

    m_hld = clf_metrics(h_pred, labels[held])
    final_map = {ep: float(rep.rewards[ep - 1]) for ep in range(1, n_stream + 1)}
    trk = tracker.summary(final_map)
    return {
        **trk,
        "holdout_acc": float(m_hld["acc"]),
        "holdout_f1": float(m_hld["f1"]),
        "holdout_fp": int(m_hld["fp"]),
        "holdout_tp": int(m_hld["tp"]),
        "holdout_true": int(m_hld["true_pos"]),
    }


def evaluate_all13(rows: list[dict], data: dict, backbones: tuple[str, ...], seeds: list[int]) -> list[dict]:
    labels = np.array([r["reward"] == 5 for r in rows])
    scores = data["scores"]
    all_rows: list[dict] = []

    for bb in backbones:
        F_mat = data[bb]
        for t_idx, src in enumerate(sorted(ALL13_TASKS)):
            tname = ALL13_TASKS[src][0]
            indices = [i for i, r in enumerate(rows) if r["source"] == src]
            anchors, stream, held = grouped_split(rows, indices)
            threshold = float(np.nextafter(scores[anchors].min(), -np.inf))
            e = F_mat[anchors]
            dmat = np.maximum(0.0, 1.0 - e @ e.T)
            np.fill_diagonal(dmat, np.inf)
            radius = float(np.median(dmat.min(axis=1)) / 2)

            for seed in seeds:
                rng = np.random.default_rng(seed)
                order = rng.permutation(stream)
                truth_stream = [int(labels[idx]) for idx in order]

                for s_idx, (sc_name, sc_cfg) in enumerate(SCENARIOS.items()):
                    events = generate_operator_log_stream(
                        truth_stream,
                        seed=seed * 1009 + t_idx * 37 + s_idx,
                        **sc_cfg,
                    )
                    by_step: dict[int, list] = defaultdict(list)
                    for ev in events:
                        if 1 <= ev.arrive_step <= len(order):
                            by_step[ev.arrive_step].append(ev)

                    for arm in ARMS:
                        res = run_single_episode_stream(
                            arm,
                            order,
                            held,
                            e,
                            radius,
                            threshold,
                            scores,
                            F_mat,
                            labels,
                            by_step,
                            seed,
                        )
                        all_rows.append({
                            "backbone": bb,
                            "scenario": sc_name,
                            "task": tname,
                            "seed": seed,
                            "arm": arm,
                            "generated_log_events": len(events),
                            "delivered_log_events": sum(len(v) for v in by_step.values()),
                            **res,
                        })
    return all_rows


def aggregate_rows(all_rows: list[dict]) -> dict:
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in all_rows:
        groups[(r["backbone"], r["scenario"], r["arm"])].append(r)

    metrics = (
        "delivered_log_events",
        "direct_log_fp_hits",
        "total_issued_fp",
        "detected_fp_total",
        "detected_fp_direct",
        "detected_fp_generalized",
        "fp_detection_rate",
        "fp_detection_lag_mean",
        "fp_detection_lag_median",
        "fp_detection_lag_p90",
        "final_replay_fp",
        "tp_recall",
        "tp_retention_rate",
        "revoked_tp",
        "holdout_acc",
        "holdout_f1",
        "holdout_fp",
    )
    out = {}
    for (bb, sc, arm), grp in sorted(groups.items()):
        d = {"runs": len(grp)}
        for m in metrics:
            vals = [float(r[m]) for r in grp if r.get(m) is not None]
            d[f"{m}_mean"] = float(np.mean(vals)) if vals else None
            d[f"{m}_std"] = float(np.std(vals)) if vals else None
        out[f"{bb}__{sc}__{arm}"] = d
    return out


def _fmt(v: float | None, scale: float = 1.0, fmt: str = ".1f") -> str:
    return "-" if v is None else format(v * scale, fmt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=RESULTS_DIR / "passive_feedback", nargs="?")
    parser.add_argument("--backbones", nargs="+", default=["dinov2", "qwen_vl"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(19, 29)))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    rows = prepare_all13(ROBOREWARD_ALL13_CACHE)
    data = extract_features_all13(ROBOREWARD_ALL13_CACHE, rows)
    bench_rows = evaluate_all13(rows, data, tuple(args.backbones), args.seeds)
    agg = aggregate_rows(bench_rows)

    summary = {
        "total_videos": len(rows),
        "num_tasks": len(ALL13_TASKS),
        "backbones": args.backbones,
        "seeds": args.seeds,
        "scenarios": SCENARIOS,
        "arms": list(ARMS),
        "aggregate": agg,
    }
    out_path = args.output / "offline_all13_passive_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Offline All-13 RoboRewardBench Popup-Free Operator-Log Validation ===", flush=True)
    for bb in args.backbones:
        for sc in SCENARIOS:
            print(f"\n[{bb} | {sc}]", flush=True)
            for arm in ARMS:
                v = agg[f"{bb}__{sc}__{arm}"]
                print(
                    f"  {arm:26s} | issFP={_fmt(v['total_issued_fp_mean'])} hits={_fmt(v['direct_log_fp_hits_mean'])} "
                    f"detFP={_fmt(v['detected_fp_total_mean'])} (dir={_fmt(v['detected_fp_direct_mean'])}, gen={_fmt(v['detected_fp_generalized_mean'])}) | "
                    f"detRate={_fmt(v['fp_detection_rate_mean'], 100.0)}% | "
                    f"lag(mean/med)={_fmt(v['fp_detection_lag_mean_mean'])}/{_fmt(v['fp_detection_lag_median_mean'])} | "
                    f"repFP={_fmt(v['final_replay_fp_mean'])} tpRet={_fmt(v['tp_retention_rate_mean'], 100.0)}% | "
                    f"hldAcc={_fmt(v['holdout_acc_mean'], 100.0, '.1f')}% hldF1={_fmt(v['holdout_f1_mean'], 1.0, '.3f')}",
                    flush=True,
                )
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
