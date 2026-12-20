"""Offline ablation of OOD-inflated VLM perplexity across all 13 RoboRewardBench real tasks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
RB_DIR = SCRIPT_DIR.parents[1] / "roborewardbench"
if str(RB_DIR) not in sys.path:
    sys.path.insert(0, str(RB_DIR))

from eval_real_5tasks import ReplayArray, clf_metrics, conformal_purify, predict_conformal  # noqa: E402
from eval_real_all13 import ALL13_TASKS  # noqa: E402
from pilot import grouped_split, video_frames  # noqa: E402

from cover.online_head_verify import DualSpeedCoVeR
from cover.ood_ppl import OODPerplexityGate, binary_ppl, extract_vlm_logits
from cover.paths import (
    MODEL_PATH,
    PPL_ABLATION_CACHE,
    PPL_LOGITS_PATH,
    ROBOREWARD_ALL13_CACHE as ALL13_CACHE,
)
from cover.usb_perception import USBScorer


def compute_auroc(scores: np.ndarray, binary_targets: np.ndarray) -> float | None:
    """Exact rank-sum AUROC with tie averaging, avoiding sklearn dependency."""
    pos = np.asarray(binary_targets, dtype=bool)
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    ranks = np.empty_like(sorted_s, dtype=np.float64)
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(ranks[pos].sum())
    return float((rank_sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def load_or_extract_logits(out_root: Path, rows: list[dict], feat_data: dict) -> dict[str, np.ndarray]:
    """Extract and cache Qwen3-VL decision-token logits across all 679 RoboRewardBench videos."""
    out_root.mkdir(parents=True, exist_ok=True)
    logit_path = out_root / "logits_all13.npz"
    if not logit_path.is_file() and PPL_LOGITS_PATH.is_file():
        logit_path = PPL_LOGITS_PATH
    if logit_path.is_file():
        with np.load(logit_path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
    else:
        n = len(rows)
        scores = np.empty(n, dtype=np.float64)
        z_true = np.empty(n, dtype=np.float64)
        z_false = np.empty(n, dtype=np.float64)
        z_diff = np.empty(n, dtype=np.float64)
        z_true_bare = np.empty(n, dtype=np.float64)
        z_false_bare = np.empty(n, dtype=np.float64)
        ppl_bin = np.empty(n, dtype=np.float64)
        ppl_non_eos = np.empty(n, dtype=np.float64)

        scorer = USBScorer(MODEL_PATH, torch.device("cuda"))
        try:
            for i, row in enumerate(rows):
                clip = video_frames(ALL13_CACHE / "videos" / row["file_name"])
                res = extract_vlm_logits(scorer, clip, row["task"])
                scores[i] = res["score"]
                z_true[i] = res["z_true"]
                z_false[i] = res["z_false"]
                z_diff[i] = res["z_diff"]
                z_true_bare[i] = res["z_true_bare"]
                z_false_bare[i] = res["z_false_bare"]
                ppl_bin[i] = res["ppl_bin"]
                ppl_non_eos[i] = res["ppl_non_eos"]
                if (i + 1) % 100 == 0 or i + 1 == n:
                    print(f"Extracted Qwen3-VL logits for {i + 1}/{n} videos", flush=True)
        finally:
            del scorer
            torch.cuda.empty_cache()

        data = {
            "scores": scores,
            "z_true": z_true,
            "z_false": z_false,
            "z_diff": z_diff,
            "z_true_bare": z_true_bare,
            "z_false_bare": z_false_bare,
            "ppl_bin": ppl_bin,
            "ppl_non_eos": ppl_non_eos,
        }
        np.savez_compressed(logit_path, **data)

    max_diff = float(np.max(np.abs(data["scores"] - feat_data["scores"])))
    print(f"Score parity check max(|scores - cached_scores|) = {max_diff:.6f}", flush=True)
    assert max_diff < 0.05, f"Score mismatch too large: {max_diff}"
    return data


def run_overconfidence_diagnostic(rows: list[dict], feat_data: dict, logit_data: dict) -> dict:
    """Measure Qwen3-VL overconfidence on FP / near-misses and error-detection AUROC."""
    labels = np.array([r["reward"] == 5 for r in rows])
    rewards = np.array([r["reward"] for r in rows])
    scores = feat_data["scores"]
    z_diff = logit_data["z_diff"]
    ppl_bin = logit_data["ppl_bin"]
    ppl_non_eos = logit_data["ppl_non_eos"]

    eval_idx = []
    raw_preds = []
    ood_ppl_dino = {}
    ood_ppl_qwen = {}
    dnorm_dino = {}

    for src in sorted(ALL13_TASKS):
        indices = [i for i, r in enumerate(rows) if r["source"] == src]
        anchors, stream, held = grouped_split(rows, indices)
        thr = float(np.nextafter(scores[anchors].min(), -np.inf))

        cov_d = _init_anchor_cov(feat_data["dinov2"], anchors)
        cov_q = _init_anchor_cov(feat_data["qwen_vl"], anchors)
        nov_thr_d = cov_d.effective_novelty_threshold()
        nov_thr_q = cov_q.effective_novelty_threshold()

        for idx in stream + held:
            eval_idx.append(idx)
            raw_preds.append(bool(scores[idx] > thr))
            _, _, nov_d = cov_d.head.predict(feat_data["dinov2"][idx])
            _, _, nov_q = cov_q.head.predict(feat_data["qwen_vl"][idx])
            dn_d = max(0.0, float(nov_d) / max(nov_thr_d, 1e-6))
            dn_q = max(0.0, float(nov_q) / max(nov_thr_q, 1e-6))
            dnorm_dino[idx] = dn_d
            ood_ppl_dino[idx] = binary_ppl(z_diff[idx], temperature=1.0 + 4.0 * dn_d)
            ood_ppl_qwen[idx] = binary_ppl(z_diff[idx], temperature=1.0 + 4.0 * dn_q)

    eval_idx_arr = np.asarray(eval_idx, dtype=int)
    raw_arr = np.asarray(raw_preds, dtype=bool)
    truth_arr = labels[eval_idx_arr]
    rew_arr = rewards[eval_idx_arr]

    groups = {
        "TP": raw_arr & truth_arr,
        "FP": raw_arr & (~truth_arr),
        "TN": (~raw_arr) & (~truth_arr),
        "FN": (~raw_arr) & truth_arr,
        "near_miss_r4": rew_arr == 4,
    }
    group_stats = {}
    for name, mask in groups.items():
        idxs = eval_idx_arr[mask]
        if len(idxs) == 0:
            continue
        group_stats[name] = {
            "count": int(len(idxs)),
            "z_diff_mean": float(np.mean(z_diff[idxs])),
            "z_diff_median": float(np.median(z_diff[idxs])),
            "ppl_bin_mean": float(np.mean(ppl_bin[idxs])),
            "ppl_bin_median": float(np.median(ppl_bin[idxs])),
            "ppl_non_eos_mean": float(np.mean(ppl_non_eos[idxs])),
            "ppl_non_eos_median": float(np.median(ppl_non_eos[idxs])),
            "ood_ppl_dino_mean": float(np.mean([ood_ppl_dino[int(i)] for i in idxs])),
            "ood_ppl_dino_median": float(np.median([ood_ppl_dino[int(i)] for i in idxs])),
        }

    err_target = raw_arr != truth_arr
    raw_ppl_eval = ppl_bin[eval_idx_arr]
    raw_abs_margin_eval = -np.abs(z_diff[eval_idx_arr])
    ood_dino_eval = np.array([ood_ppl_dino[int(i)] for i in eval_idx_arr])
    ood_qwen_eval = np.array([ood_ppl_qwen[int(i)] for i in eval_idx_arr])
    dnorm_eval = np.array([dnorm_dino[int(i)] for i in eval_idx_arr])

    pos_mask = raw_arr
    fp_among_pos = ~truth_arr[pos_mask]
    auroc = {
        "all_err_raw_ppl_bin": compute_auroc(raw_ppl_eval, err_target),
        "all_err_neg_abs_z_diff": compute_auroc(raw_abs_margin_eval, err_target),
        "all_err_cold_ood_ppl_dino": compute_auroc(ood_dino_eval, err_target),
        "all_err_cold_ood_ppl_qwen": compute_auroc(ood_qwen_eval, err_target),
        "all_err_cold_dnorm_dino": compute_auroc(dnorm_eval, err_target),
        "pos_fp_raw_ppl_bin": compute_auroc(raw_ppl_eval[pos_mask], fp_among_pos),
        "pos_fp_cold_ood_ppl_dino": compute_auroc(ood_dino_eval[pos_mask], fp_among_pos),
        "pos_fp_cold_ood_ppl_qwen": compute_auroc(ood_qwen_eval[pos_mask], fp_among_pos),
        "pos_fp_cold_dnorm_dino": compute_auroc(dnorm_eval[pos_mask], fp_among_pos),
    }

    print("\n=== VLM Overconfidence Diagnostic (679 videos, non-anchor split) ===", flush=True)
    for g, st in group_stats.items():
        print(
            f"  {g:12s} (n={st['count']:3d}) | z_diff={st['z_diff_mean']:+6.3f} (med={st['z_diff_median']:+6.3f}) | "
            f"ppl_bin={st['ppl_bin_mean']:.3f} (med={st['ppl_bin_median']:.3f}) | "
            f"ppl_non_eos={st['ppl_non_eos_mean']:.2f} | ood_ppl_dino={st['ood_ppl_dino_mean']:.3f}",
            flush=True,
        )
    print("  Error-detection AUROC:", {k: (round(v, 4) if v is not None else None) for k, v in auroc.items()}, flush=True)
    return {"groups": group_stats, "auroc": auroc, "num_eval_videos": int(len(eval_idx_arr))}


def _init_anchor_cov(F_mat: np.ndarray, anchors: list[int], seed: int = 0) -> DualSpeedCoVeR:
    e = F_mat[anchors]
    dmat = np.maximum(0.0, 1.0 - e @ e.T)
    np.fill_diagonal(dmat, np.inf)
    radius = float(np.median(dmat.min(axis=1)) / 2.0)
    cov = DualSpeedCoVeR(radius, 0.1, seed=seed)
    for a_vec in e:
        cov.add_label(a_vec, 1)
    return cov


def evaluate_stream_arm(
    arm: str,
    *,
    F_mat: np.ndarray,
    scores: np.ndarray,
    z_diff: np.ndarray,
    labels: np.ndarray,
    near_mask: np.ndarray,
    anchors: list[int],
    order: np.ndarray,
    held: list[int],
    threshold: float,
    eff_budget: int,
    seed: int,
    ood_lambda: float = 4.0,
    tau_init: float = 1.65,
) -> dict:
    """Run one offline stream arm isolating query strategy while keeping DualSpeedCoVeR + Conformal fixed."""
    cov = _init_anchor_cov(F_mat, anchors, seed=seed)
    rep = ReplayArray(len(order))
    iss = np.zeros(len(order), dtype=bool)
    queried_cur = np.zeros(len(order), dtype=bool)
    query_positions: list[float] = []
    rng = np.random.default_rng(seed + 1009)
    queries = hist_q = revoked = 0
    hist_interval = max(2, len(order) // max(1, eff_budget // 2))

    if arm == "raw_vlm":
        for t, idx in enumerate(order):
            r = int(scores[idx] > threshold)
            rep.rewards[t] = r
            iss[t] = bool(r)
        h_pred = np.array([scores[i] > threshold for i in held], dtype=bool)
        final_tau = None
    elif arm in ("cover_v3", "cover_v3_uncapped"):
        for t, idx in enumerate(order):
            pr, prob, _ = cov.propose(F_mat[idx], scores[idx], threshold)
            conf = None
            want_cur = prob >= 0.99 or (pr == 1 and rng.random() < prob)
            if queries < eff_budget and want_cur:
                queries += 1
                conf = int(labels[idx])
                cov.add_label(F_mat[idx], conf, hard=(pr != conf))
                pr = conf
                queried_cur[t] = True
                query_positions.append(t / max(1, len(order) - 1))
                revoked += conformal_purify(cov, rep)
            elif queries < eff_budget and (t % hist_interval == 0):
                cand = cov.history_candidate(rep)
                if cand is not None:
                    queries += 1
                    hist_q += 1
                    query_positions.append(t / max(1, len(order) - 1))
                    cov.confirm_history(cand, int(labels[order[cand.index]]))
                    revoked += conformal_purify(cov, rep)
            rep.rewards[t] = pr
            cov.remember(t, F_mat[idx], scores[idx] > threshold, conf)
            iss[t] = bool(pr)
        h_pred = np.array([predict_conformal(cov, F_mat[i], scores[i], threshold) for i in held], dtype=bool)
        final_tau = None
    else:
        base_arm = arm.replace("_uncapped", "")
        is_uncapped = arm.endswith("_uncapped")
        target_rate = 0.25 if is_uncapped else (eff_budget / max(1, len(order)))
        if base_arm == "raw_vlm_ppl":
            gate = OODPerplexityGate(
                ood_lambda=ood_lambda, tau_init=tau_init, use_ood=False, use_relevance_gate=False, fuse_head=False, dynamic_tau=False
            )
            allow_hist = False
        elif base_arm == "ood_ppl":
            gate = OODPerplexityGate(
                ood_lambda=ood_lambda, tau_init=tau_init, use_ood=True, use_relevance_gate=False, fuse_head=False, dynamic_tau=False
            )
            allow_hist = False
        elif base_arm == "ood_ppl_gated_dyn":
            gate = OODPerplexityGate(
                ood_lambda=ood_lambda,
                tau_init=tau_init,
                target_rate=target_rate,
                use_ood=True,
                use_relevance_gate=True,
                fuse_head=False,
                dynamic_tau=True,
            )
            allow_hist = True
        elif base_arm == "ood_ppl_fused_dyn":
            gate = OODPerplexityGate(
                ood_lambda=ood_lambda,
                tau_init=tau_init,
                target_rate=target_rate,
                use_ood=True,
                use_relevance_gate=True,
                fuse_head=True,
                dynamic_tau=True,
            )
            allow_hist = True
        elif base_arm == "ood_ppl_fused_free":
            gate = OODPerplexityGate(
                ood_lambda=ood_lambda, tau_init=tau_init, use_ood=True, use_relevance_gate=True, fuse_head=True, dynamic_tau=False
            )
            allow_hist = True
        else:
            raise ValueError(f"Unknown arm: {arm}")

        for t, idx in enumerate(order):
            gres = gate.evaluate(cov, F_mat[idx], float(scores[idx]), threshold, float(z_diff[idx]))
            pr = gres["prov"]
            if (not gres["want_query"]) and (not gres["relevant"]) and cov.head.alphas is not None and cov.n_neg >= 3:
                pr = int(predict_conformal(cov, F_mat[idx], scores[idx], threshold))
            conf = None
            did_query = False
            if queries < eff_budget and gres["want_query"]:
                queries += 1
                conf = int(labels[idx])
                cov.add_label(F_mat[idx], conf, hard=(pr != conf))
                pr = conf
                queried_cur[t] = True
                did_query = True
                query_positions.append(t / max(1, len(order) - 1))
                revoked += conformal_purify(cov, rep)
            elif allow_hist and queries < eff_budget and (t % hist_interval == 0):
                cand = cov.history_candidate(rep)
                if cand is not None:
                    queries += 1
                    hist_q += 1
                    did_query = True
                    query_positions.append(t / max(1, len(order) - 1))
                    cov.confirm_history(cand, int(labels[order[cand.index]]))
                    revoked += conformal_purify(cov, rep)
            gate.observe_step(did_query)
            rep.rewards[t] = pr
            cov.remember(t, F_mat[idx], scores[idx] > threshold, conf)
            iss[t] = bool(pr)
        h_pred = np.array([predict_conformal(cov, F_mat[i], scores[i], threshold) for i in held], dtype=bool)
        final_tau = gate.tau

    m_iss = clf_metrics(iss, labels[order])
    m_rep = clf_metrics(rep.rewards >= 0.5, labels[order])
    m_hld = clf_metrics(h_pred, labels[held])
    unqueried = ~queried_cur
    auto_acc = float(((iss[unqueried]) == labels[order][unqueried]).mean()) if unqueried.any() else None

    return {
        "queries": int(queries),
        "query_rate": float(queries / max(1, len(order))),
        "history_queries": int(hist_q),
        "revoked": int(revoked),
        "issued_fp": int(m_iss["fp"]),
        "replay_fp": int(m_rep["fp"]),
        "stream_acc": float(m_rep["acc"]),
        "auto_stream_acc": auto_acc,
        "holdout_acc": float(m_hld["acc"]),
        "holdout_f1": float(m_hld["f1"]),
        "holdout_fp": int(m_hld["fp"]),
        "holdout_near_miss_fp": int((h_pred & near_mask[held]).sum()),
        "query_pos_mean": float(np.mean(query_positions)) if query_positions else None,
        "final_tau": final_tau,
    }


def aggregate_rows(rows_out: list[dict], group_keys: tuple[str, ...]) -> dict[str, dict]:
    metrics = (
        "queries",
        "query_rate",
        "revoked",
        "issued_fp",
        "replay_fp",
        "stream_acc",
        "auto_stream_acc",
        "holdout_acc",
        "holdout_f1",
        "holdout_fp",
        "holdout_near_miss_fp",
        "query_pos_mean",
    )
    grouped = defaultdict(list)
    for r in rows_out:
        grouped[tuple(r[k] for k in group_keys)].append(r)

    summary = {}
    for gk, grp in sorted(grouped.items()):
        key = "_".join(str(x) for x in gk)
        d = {"runs": len(grp)}
        for m in metrics:
            vals = [float(x[m]) for x in grp if x[m] is not None]
            d[m] = float(np.mean(vals)) if vals else None
        summary[key] = d
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PPL_ABLATION_CACHE)
    args = parser.parse_args()

    rows = json.loads((ALL13_CACHE / "manifest.json").read_text())["rows"]
    with np.load(ALL13_CACHE / "features_all13.npz", allow_pickle=False) as f:
        feat_data = {k: f[k] for k in f.files}
    logit_data = load_or_extract_logits(args.output, rows, feat_data)

    diag = run_overconfidence_diagnostic(rows, feat_data, logit_data)

    labels = np.array([r["reward"] == 5 for r in rows])
    near_mask = np.array([r["reward"] == 4 for r in rows])
    scores = feat_data["scores"]
    z_diff = logit_data["z_diff"]

    fixed_arms = (
        "raw_vlm",
        "raw_vlm_ppl",
        "cover_v3",
        "ood_ppl",
        "ood_ppl_gated_dyn",
        "ood_ppl_fused_dyn",
    )
    uncapped_arms = (
        "cover_v3_uncapped",
        "raw_vlm_ppl_uncapped",
        "ood_ppl_uncapped",
        "ood_ppl_gated_dyn_uncapped",
        "ood_ppl_fused_free_uncapped",
    )

    main_rows = []
    sweep_rows = []

    for bb in ("dinov2", "qwen_vl"):
        F_mat = feat_data[bb]
        for src in sorted(ALL13_TASKS):
            tname = ALL13_TASKS[src][0]
            indices = [i for i, r in enumerate(rows) if r["source"] == src]
            anchors, stream, held = grouped_split(rows, indices)
            threshold = float(np.nextafter(scores[anchors].min(), -np.inf))

            for seed in range(19, 29):
                rng = np.random.default_rng(seed)
                order = rng.permutation(stream)
                for budget in (8, 16, "uncapped"):
                    eff_budget = len(order) if budget == "uncapped" else min(int(budget), len(order))
                    arms = uncapped_arms if budget == "uncapped" else fixed_arms
                    for arm in arms:
                        res = evaluate_stream_arm(
                            arm,
                            F_mat=F_mat,
                            scores=scores,
                            z_diff=z_diff,
                            labels=labels,
                            near_mask=near_mask,
                            anchors=anchors,
                            order=order,
                            held=held,
                            threshold=threshold,
                            eff_budget=eff_budget,
                            seed=seed,
                        )
                        main_rows.append({"backbone": bb, "task": tname, "seed": seed, "budget": f"B{budget}", "arm": arm, **res})

                if bb == "dinov2":
                    eff16 = min(16, len(order))
                    for lam in (0.0, 1.0, 2.0, 4.0, 8.0):
                        for arm in ("ood_ppl", "ood_ppl_gated_dyn"):
                            res = evaluate_stream_arm(
                                arm,
                                F_mat=F_mat,
                                scores=scores,
                                z_diff=z_diff,
                                labels=labels,
                                near_mask=near_mask,
                                anchors=anchors,
                                order=order,
                                held=held,
                                threshold=threshold,
                                eff_budget=eff16,
                                seed=seed,
                                ood_lambda=lam,
                            )
                            sweep_rows.append({"ood_lambda": lam, "task": tname, "seed": seed, "arm": arm, **res})

    main_agg = aggregate_rows(main_rows, ("backbone", "budget", "arm"))
    sweep_agg = aggregate_rows(sweep_rows, ("arm", "ood_lambda"))

    out = {
        "total_videos": len(rows),
        "num_tasks": len(ALL13_TASKS),
        "diagnostic": diag,
        "aggregate": main_agg,
        "lambda_sweep_dinov2_B16": sweep_agg,
    }
    out_path = args.output / "offline_all13_summary.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== Offline 13-Task x 10-Seed Main Comparison (130 runs/row) ===", flush=True)
    for k, v in main_agg.items():
        auto_s = f"{v['auto_stream_acc']:.3f}" if v["auto_stream_acc"] is not None else "  -  "
        qpos_s = f"{v['query_pos_mean']:.2f}" if v["query_pos_mean"] is not None else " -  "
        print(
            f"{k:44s} | q={v['queries']:4.1f} ({v['query_rate']*100:4.1f}%) | issFP={v['issued_fp']:4.1f} "
            f"repFP={v['replay_fp']:4.1f} rev={v['revoked']:4.1f} | autoAcc={auto_s} hldAcc={v['holdout_acc']:.3f} "
            f"hldF1={v['holdout_f1']:.3f} qPos={qpos_s}",
            flush=True,
        )

    print("\n=== OOD Lambda Sweep (dinov2, B=16) ===", flush=True)
    for k, v in sweep_agg.items():
        auto_s = f"{v['auto_stream_acc']:.3f}" if v["auto_stream_acc"] is not None else "  -  "
        print(
            f"{k:32s} | q={v['queries']:4.1f} | issFP={v['issued_fp']:4.1f} repFP={v['replay_fp']:4.1f} | "
            f"autoAcc={auto_s} hldAcc={v['holdout_acc']:.3f} hldF1={v['holdout_f1']:.3f}",
            flush=True,
        )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
