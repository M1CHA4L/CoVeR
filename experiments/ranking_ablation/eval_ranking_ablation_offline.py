"""Fixed-pool confirmation ranking ablation on all 13 RoboRewardBench tasks (679 videos x 10 seeds)."""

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
for d in (RB_DIR, PPL_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from eval_offline_ppl_all13 import _init_anchor_cov, load_or_extract_logits  # noqa: E402
from eval_real_5tasks import ReplayArray, clf_metrics, conformal_purify, predict_conformal  # noqa: E402
from eval_real_all13 import ALL13_TASKS, extract_features_all13, prepare_all13  # noqa: E402
from pilot import grouped_split  # noqa: E402

from cover.paths import RESULTS_DIR, ROBOREWARD_ALL13_CACHE  # noqa: E402
from cover.query_rankers import RANKERS, select_next_candidate  # noqa: E402


def evaluate_offline_ranking(
    rows: list[dict],
    feat_data: dict,
    logit_data: dict,
    *,
    backbones: tuple[str, ...],
    seeds: list[int],
    fixed_k: int,
    ood_lambda: float,
) -> dict:
    labels = np.array([r["reward"] == 5 for r in rows])
    scores = feat_data["scores"]
    z_diff = logit_data["z_diff"]

    grouped: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for bb in backbones:
        F_mat = feat_data[bb]
        for src in sorted(ALL13_TASKS):
            indices = [i for i, r in enumerate(rows) if r["source"] == src]
            anchors, stream, held = grouped_split(rows, indices)
            threshold = float(np.nextafter(scores[anchors].min(), -np.inf))
            held_truth = labels[held]
            n_held_neg = int((~held_truth).sum())
            n_held_pos = int(held_truth.sum())

            for seed in seeds:
                rng = np.random.default_rng(seed)
                order = rng.permutation(stream)
                order_truth = labels[order]
                raw_pos_mask = np.array([scores[idx] > threshold for idx in order], dtype=bool)
                stream_fp_tot = int(np.count_nonzero(raw_pos_mask & ~order_truth))
                stream_tp_tot = int(np.count_nonzero(raw_pos_mask & order_truth))
                eff_k = min(fixed_k, int(raw_pos_mask.sum()))
                if eff_k == 0:
                    continue

                for ranker in RANKERS:
                    cov = _init_anchor_cov(F_mat, anchors, seed=seed)
                    rep = ReplayArray(len(order))
                    remaining = []
                    for t, idx in enumerate(order):
                        r = int(raw_pos_mask[t])
                        rep.rewards[t] = float(r)
                        cov.remember(t, F_mat[idx], bool(r), None)
                        if r == 1:
                            remaining.append({
                                "id": t,
                                "idx": int(idx),
                                "feat": F_mat[idx],
                                "score": float(scores[idx]),
                                "z_diff": float(z_diff[idx]),
                                "truth": int(labels[idx]),
                                "raw_rew": 1,
                            })

                    rank_rng = np.random.default_rng(seed * 313 + 17)
                    direct_fp_hits = 0
                    for k in range(1, eff_k + 1):
                        chosen = select_next_candidate(
                            ranker,
                            cov,
                            remaining,
                            threshold=threshold,
                            ood_lambda=ood_lambda,
                            rng=rank_rng,
                        )
                        remaining.remove(chosen)
                        t_pos = chosen["id"]
                        truth = chosen["truth"]
                        direct_fp_hits += int(truth == 0)
                        cov.terminals[t_pos].confirmed_label = truth
                        cov.add_label(chosen["feat"], truth, hard=(1 != truth))
                        conformal_purify(cov, rep)

                        rep_pos = rep.rewards >= 0.5
                        rem_fp = int(np.count_nonzero(rep_pos & ~order_truth))
                        rem_tp = int(np.count_nonzero(rep_pos & order_truth))
                        hist_fp_elim = stream_fp_tot - rem_fp
                        hist_tp_rev = stream_tp_tot - rem_tp

                        h_pred = np.array([predict_conformal(cov, F_mat[i], scores[i], threshold) for i in held], dtype=bool)
                        m_hld = clf_metrics(h_pred, held_truth)
                        grouped[(bb, ranker, k)].append({
                            "direct_fp_hits": direct_fp_hits,
                            "direct_fp_hit_rate": float(direct_fp_hits / k),
                            "hist_fp_eliminated": int(hist_fp_elim),
                            "fp_eliminated_per_confirm": float(hist_fp_elim / k),
                            "hist_fp_elim_rate": float(hist_fp_elim / stream_fp_tot) if stream_fp_tot > 0 else None,
                            "hist_tp_retained": int(rem_tp),
                            "hist_tp_revoked": int(hist_tp_rev),
                            "hist_tp_retention_rate": float(rem_tp / stream_tp_tot) if stream_tp_tot > 0 else None,
                            "holdout_acc": float(m_hld["acc"]),
                            "holdout_f1": float(m_hld["f1"]),
                            "holdout_fp_rate": float(m_hld["fp"] / n_held_neg) if n_held_neg > 0 else None,
                            "holdout_tp_recall": float(m_hld["tp"] / n_held_pos) if n_held_pos > 0 else None,
                        })

    metrics = (
        "direct_fp_hits",
        "direct_fp_hit_rate",
        "hist_fp_eliminated",
        "fp_eliminated_per_confirm",
        "hist_fp_elim_rate",
        "hist_tp_retained",
        "hist_tp_revoked",
        "hist_tp_retention_rate",
        "holdout_acc",
        "holdout_f1",
        "holdout_fp_rate",
        "holdout_tp_recall",
    )
    summary = {}
    for bb in backbones:
        summary[bb] = {}
        for ranker in RANKERS:
            rows_k = []
            for k in range(1, fixed_k + 1):
                grp = grouped[(bb, ranker, k)]
                if not grp:
                    continue
                d = {"k": k, "runs": len(grp)}
                for m in metrics:
                    vals = [float(x[m]) for x in grp if x.get(m) is not None]
                    d[f"{m}_mean"] = float(np.mean(vals)) if vals else None
                    d[f"{m}_std"] = float(np.std(vals)) if vals else None
                rows_k.append(d)
            summary[bb][ranker] = rows_k
    return summary


def _fmt(v: float | None, scale: float = 1.0, fmt: str = ".2f") -> str:
    return "-" if v is None else format(v * scale, fmt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=RESULTS_DIR / "ranking_ablation", nargs="?")
    parser.add_argument("--backbones", nargs="+", default=["dinov2", "qwen_vl"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(19, 29)))
    parser.add_argument("--fixed-k", type=int, default=8)
    parser.add_argument("--ood-lambda", type=float, default=4.0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    rows = prepare_all13(ROBOREWARD_ALL13_CACHE)
    feat_data = extract_features_all13(ROBOREWARD_ALL13_CACHE, rows)
    logit_data = load_or_extract_logits(RESULTS_DIR / "ppl_ablation", rows, feat_data)

    agg = evaluate_offline_ranking(
        rows,
        feat_data,
        logit_data,
        backbones=tuple(args.backbones),
        seeds=args.seeds,
        fixed_k=args.fixed_k,
        ood_lambda=args.ood_lambda,
    )
    out = {
        "total_videos": len(rows),
        "num_tasks": len(ALL13_TASKS),
        "backbones": args.backbones,
        "seeds": args.seeds,
        "fixed_k": args.fixed_k,
        "ood_lambda": args.ood_lambda,
        "rankers": list(RANKERS),
        "aggregate": agg,
    }
    out_path = args.output / "offline_all13_ranking_summary.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Offline All-13 Fixed-Pool Ranking Ablation (Fixed Conformal Judgment, Fixed K) ===", flush=True)
    for bb in args.backbones:
        print(f"\n[Backbone: {bb}]", flush=True)
        for k in (2, 4, 6, 8):
            if k > args.fixed_k:
                continue
            print(f"  -- k={k} confirmations --", flush=True)
            for ranker in RANKERS:
                row = next((r for r in agg[bb][ranker] if r["k"] == k), None)
                if row is None:
                    continue
                print(
                    f"    {ranker:16s} | dirFP={_fmt(row['direct_fp_hits_mean'])} ({_fmt(row['direct_fp_hit_rate_mean'],100,'.1f')}%) | "
                    f"elimFP={_fmt(row['hist_fp_eliminated_mean'])} ({_fmt(row['fp_eliminated_per_confirm_mean'])}/conf, {_fmt(row['hist_fp_elim_rate_mean'],100,'.1f')}%) | "
                    f"tpRet={_fmt(row['hist_tp_retention_rate_mean'],100,'.1f')}% | "
                    f"hldAcc={_fmt(row['holdout_acc_mean'],100,'.1f')}% hldF1={_fmt(row['holdout_f1_mean'],1,'.3f')} "
                    f"hldFPR={_fmt(row['holdout_fp_rate_mean'],100,'.1f')}%",
                    flush=True,
                )
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
