"""Offline multi-task x multi-seed evaluation of:
  1. Localized Correction Head vs Original Global Head (Goal 1)
  2. Relative Gain Fragility (% gain eliminated, valid vs zero-collapse decomposition,
     policy ranking preservation, multi-checkpoint Kendall tau & Top-1 regret,
     and pre-audit warning AUROC) (Goal 2)
  3. Head-to-head comparison against strong baselines IDRL and Error Risk (Goal 3)

Reads archived probe banks (`case`, `main` 5x5=300 folds, `demo` 3x5=180 folds)
read-only and writes all outputs under `results/localized_gain_audit/`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from cover import bidirectional_audit as ba
from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score
from experiments.visual_audit import localized_gain_query as lgq
from experiments.visual_audit.summarize_multitask_audit import SEEDS, TASKS
from experiments.visual_audit.summarize_ungated_audit import clustered_auc

DEMO_TASKS: tuple[str, ...] = ("usb_insertion", "place_in_bin", "push_cube")
HEAD_MODES: tuple[str, ...] = ("orig_global", "localized")
EVAL_METHODS: tuple[str, ...] = ("unchanged", "random", "risk", "idrl", "cf", "fragility", "uniform")


def _load_verifier_fast(z: Any, step: int, head_mode: str) -> tuple[DualSpeedCoVeR, float]:
    """Reconstruct checkpoint verifier with bit-exact RNG sequence and single final `_fit()`."""
    radius = float(z["radius"])
    cutoff = float(z["cutoff"])
    seed = int(z["seed"])
    if head_mode == "orig_global":
        ver = DualSpeedCoVeR.make_calibrated(radius, 0.10, seed=seed, hard_weight=2.0)
    elif head_mode == "localized":
        ver = DualSpeedCoVeR.make_localized(radius, 0.10, seed=seed, hard_weight=2.0)
    else:
        raise ValueError(f"Unknown head_mode: {head_mode}")

    p = f"ver_{int(step)}"
    feats = np.asarray(z[f"{p}_features"], dtype=np.float32)
    labels = np.asarray(z[f"{p}_labels"], dtype=int)
    weights = np.asarray(z[f"{p}_weights"], dtype=np.float64)
    priors = np.asarray(z[f"{p}_priors"], dtype=np.float64)
    positives = np.asarray(z[f"{p}_positives"], dtype=bool)
    audited = np.asarray(z[f"{p}_audited"], dtype=bool)
    aprobs = np.asarray(z[f"{p}_audit_probs"], dtype=np.float64)

    h = ver.head
    for fv, lb, wt, pr, vp, au, ap in zip(
        feats, labels, weights, priors, positives, audited, aprobs, strict=True
    ):
        lbl = int(lb)
        hard = bool(float(wt) > 1.5)
        if lbl == 1:
            ver.n_pos += 1
            if hard:
                ver.hard_positives += 1
        else:
            ver.n_neg += 1
            if hard:
                ver.hard_negatives += 1
        h.features.append(fv / max(1e-12, float(np.linalg.norm(fv))))
        h.labels.append(lbl)
        h.weights.append(ver.hard_weight if hard else 1.0)
        h.boot_weights.append(h.rng.uniform(0.4, 1.6, size=h.k))
        h.priors.append(float(pr))
        h.vlm_positives.append(bool(vp))
        h.is_audited.append(bool(au))
        h.audit_probs.append(min(1.0, float(ap)))
    if len(h.features) > 0:
        h._fit()
    return ver, cutoff


def _splits(repeats: int) -> list[tuple[list[int], list[int]]]:
    rng = np.random.default_rng(20261219)
    orders = [list(range(24)), *(rng.permutation(24).tolist() for _ in range(repeats))]
    return [(order[:12], order[12:]) for order in orders]


def _kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    n = len(a)
    conc = disc = tie_x = tie_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = a[j] - a[i]
            dy = b[j] - b[i]
            sx = 0 if abs(dx) <= 1e-12 else (1 if dx > 0 else -1)
            sy = 0 if abs(dy) <= 1e-12 else (1 if dy > 0 else -1)
            if sx == 0 and sy == 0:
                continue
            if sx == 0:
                tie_x += 1
            elif sy == 0:
                tie_y += 1
            elif sx == sy:
                conc += 1
            else:
                disc += 1
    denom = np.sqrt(float((conc + disc + tie_x) * (conc + disc + tie_y)))
    return float((conc - disc) / denom) if denom > 0.0 else 0.0


def _paired_bootstrap_ci(rows: Sequence[dict[str, Any]], deltas: Sequence[float]) -> list[float]:
    by_run: dict[tuple[str, int], list[float]] = defaultdict(list)
    for r, x in zip(rows, deltas, strict=True):
        by_run[(r["task"], int(r["seed"]))].append(float(x))
    by_task: dict[str, list[float]] = defaultdict(list)
    for (task, _), vals in sorted(by_run.items()):
        by_task[task].append(float(np.mean(vals)))
    rng = np.random.default_rng(85731)
    means = [rng.choice(vals, (10000, len(vals)), replace=True).mean(axis=1) for vals in by_task.values()]
    lo, hi = np.quantile(np.mean(means, axis=0), [0.025, 0.975])
    return [float(lo), float(hi)]


def _panel_stats(old_pred: np.ndarray, new_pred: np.ndarray, old_y: np.ndarray, new_y: np.ndarray) -> dict[str, Any]:
    p = int(old_pred.sum())
    q = int(new_pred.sum())
    n = len(old_pred)
    est = float((q - p) / n)
    act = float((int(new_y.sum()) - int(old_y.sum())) / n)
    fp = int(np.sum((old_pred == 1) & (old_y == 0)) + np.sum((new_pred == 1) & (new_y == 0)))
    fn = int(np.sum((old_pred == 0) & (old_y == 1)) + np.sum((new_pred == 0) & (new_y == 1)))
    sat0 = int((p + q == 0) and (int(old_y.sum()) + int(new_y.sum()) > 0))
    rec_drop = int((p > q) and (int(old_y.sum()) > int(new_y.sum())))
    rank_ok = int((est > 1e-9 and act > 1e-9) or (est < -1e-9 and act < -1e-9)) if abs(act) > 1e-9 else 0
    return {
        "old_pos": p,
        "new_pos": q,
        "est": est,
        "true": act,
        "mae_pp": 100.0 * abs(est - act),
        "false": int(est > 1e-9 and act <= 1e-9),
        "opposite": int(est > 1e-9 and act < -1e-9),
        "missed": int(est <= 1e-9 and act > 1e-9),
        "claims": int(est > 1e-9),
        "saturated_zero": sat0,
        "recovered_drop": rec_drop,
        "rank_ok": rank_ok,
        "rank_nonzero": int(abs(act) > 1e-9),
        "fp": fp,
        "fn": fn,
    }


def _evaluate_checkpoint_all_splits(
    task: str,
    seed: int,
    step: int,
    k_idx: int,
    ver: DualSpeedCoVeR,
    cutoff: float,
    old_recs: list[ba.OnlineEpisodeRecord],
    new_recs: list[ba.OnlineEpisodeRecord],
    y_old: np.ndarray,
    y_new: np.ndarray,
    split_list: list[tuple[list[int], list[int]]],
) -> list[dict[str, Any]]:
    """Precompute all 24x2 virtual single-query outcomes once, then score all splits exactly."""
    n_tot = len(new_recs)
    base_old = lgq.predict(ver, cutoff, old_recs)
    base_new = lgq.predict(ver, cutoff, new_recs)
    p_old_all = np.array(
        [
            ba.calibrated_pos_prob(
                ver, r.feat, prior=vlm_prior_from_score(r.score, cutoff, scale=ver.prior_scale)
            )
            for r in old_recs
        ],
        dtype=np.float64,
    )
    p_new = np.array(
        [
            ba.calibrated_pos_prob(
                ver, r.feat, prior=vlm_prior_from_score(r.score, cutoff, scale=ver.prior_scale)
            )
            for r in new_recs
        ],
        dtype=np.float64,
    )
    risk_new = np.where(base_new == 1, 1.0 - p_new, p_new)
    cov_full = lgq.kernel_posterior_cov(ver, [*old_recs, *new_recs])

    # Precompute virtual predictions for all j in 0..23 and hypothetical y in (0, 1)
    virt_old = np.empty((n_tot, 2, n_tot), dtype=int)
    virt_new = np.empty((n_tot, 2, n_tot), dtype=int)
    for j in range(n_tot):
        for lbl in (0, 1):
            copy = deepcopy(ver)
            ba._add_observation(copy, cutoff, new_recs[j], lbl)
            virt_old[j, lbl] = lgq.predict(copy, cutoff, old_recs)
            virt_new[j, lbl] = lgq.predict(copy, cutoff, new_recs)

    rows: list[dict[str, Any]] = []
    for sp_idx, (a, b) in enumerate(split_list):
        for fold_idx, (train_idx, test_idx) in enumerate(((a, b), (b, a))):
            tr = np.asarray(train_idx, dtype=int)
            te = np.asarray(test_idx, dtype=int)
            m = float(len(tr))

            # IDRL & Boundary-Weighted GP information on exact submatrix [old[tr], new[tr]]
            sub_idx = np.concatenate([tr, n_tot + tr])
            cov_sub = cov_full[np.ix_(sub_idx, sub_idx)]
            info = lgq.information(cov_sub, float(ver.head.novelty_lam))
            bnd_info = lgq.boundary_information(cov_sub, float(ver.head.novelty_lam), p_old_all[tr], p_new[tr])
            max_bnd = float(np.max(bnd_info)) if bnd_info.size else 0.0
            norm_bnd = bnd_info / max(1e-8, max_bnd) if max_bnd > 1e-12 else np.zeros_like(bnd_info)

            r_old_0 = float(base_old[tr].sum() / m)
            r_new_0 = float(base_new[tr].sum() / m)
            g0 = r_new_0 - r_old_0

            risk_tr = risk_new[tr]
            p1_tr = p_new[tr]
            p0_tr = 1.0 - p1_tr

            # Compute exact fragility & cf arrays on `tr` using precomputed virtual predictions
            vo_0 = virt_old[tr, 0][:, tr].sum(axis=1) / m
            vn_0 = virt_new[tr, 0][:, tr].sum(axis=1) / m
            vo_1 = virt_old[tr, 1][:, tr].sum(axis=1) / m
            vn_1 = virt_new[tr, 1][:, tr].sum(axis=1) / m
            g_0 = vn_0 - vo_0
            g_1 = vn_1 - vo_1

            collat = np.maximum(0.0, r_old_0 - vo_0)
            if g0 > 1e-9:
                raw_e0 = np.maximum(0.0, g0 - np.maximum(0.0, g_0))
                raw_e1 = np.maximum(0.0, g0 - np.maximum(0.0, g_1))
                cf_arr = p0_tr * raw_e0 + p1_tr * raw_e1
                elim_ratio = cf_arr / g0
                worst_no = raw_e0 / g0
                sd0 = np.maximum(0.0, g0 - np.maximum(-abs(g0), g_0))
                sd1 = np.maximum(0.0, g0 - np.maximum(-abs(g0), g_1))
                net0 = np.maximum(0.0, sd0 - 0.5 * collat)
                anchor_frag = (p0_tr * net0 + p1_tr * sd1) / g0
            else:
                cf_arr = np.zeros(len(tr), dtype=np.float64)
                elim_ratio = np.zeros(len(tr), dtype=np.float64)
                worst_no = np.zeros(len(tr), dtype=np.float64)
                anchor_frag = np.zeros(len(tr), dtype=np.float64)

            gain_shift = p0_tr * np.abs(g_0 - g0) + p1_tr * np.abs(g_1 - g0)
            if g0 > 1e-9:
                frag_arr = norm_bnd * (0.5 + risk_tr) + 0.35 * anchor_frag + 0.15 * gain_shift
            else:
                frag_arr = norm_bnd * (0.5 + risk_tr) + 0.20 * gain_shift

            scores = {
                "risk": risk_tr,
                "idrl": info,
                "cf": cf_arr,
                "fragility": frag_arr,
            }
            rng_seed = seed + 2 * k_idx + fold_idx + 1000 * sp_idx
            picks = {mname: lgq.select(mname, scores, rng_seed) for mname in lgq.METHODS}

            base_te = _panel_stats(base_old[te], base_new[te], y_old[te], y_new[te])
            alts: list[dict[str, Any]] = []
            for local_i, j_abs in enumerate(tr.tolist()):
                lbl = int(y_new[j_abs])
                st = _panel_stats(virt_old[j_abs, lbl, te], virt_new[j_abs, lbl, te], y_old[te], y_new[te])
                st["miss"] = int(base_new[j_abs] != lbl)
                alts.append(st)

            # Collect method outcomes directly (compact!)
            method_out: dict[str, dict[str, float]] = {"unchanged": {**base_te, "miss": 0.0}}
            for mname in lgq.METHODS:
                method_out[mname] = dict(alts[picks[mname]])
            # Exact uniform expectation across all 12 choices
            method_out["uniform"] = {
                k_m: float(np.mean([a_item[k_m] for a_item in alts])) for k_m in alts[0]
            }

            rows.append(
                {
                    "task": task,
                    "seed": int(seed),
                    "to_ep": int(step),
                    "split": int(sp_idx),
                    "fold": int(fold_idx),
                    "rank_before": float(g0),
                    "before": float(base_te["est"]),
                    "true": float(base_te["true"]),
                    "base_old_pos": int(base_te["old_pos"]),
                    "base_true_old_pos": int(y_old[te].sum()),
                    "max_cf": float(np.max(cf_arr)),
                    "max_elim_ratio": float(np.max(elim_ratio)),
                    "max_worst_no": float(np.max(worst_no)),
                    "max_anchor_frag": float(np.max(anchor_frag)),
                    "max_risk": float(np.max(risk_tr)),
                    "max_idrl": float(np.max(info)),
                    "methods": method_out,
                }
            )
    return rows


def _summarize_fold_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out_m: dict[str, dict[str, float]] = {}
    for m in EVAL_METHODS:
        vals = [r["methods"][m] for r in rows]
        tot = {k: float(sum(v[k] for v in vals)) for k in vals[0]}
        tot["mae_pp"] /= len(rows)
        tot["strict_rank_acc"] = (
            float(tot["rank_ok"] / tot["rank_nonzero"]) if tot["rank_nonzero"] > 0 else 0.0
        )
        tot["queries"] = 0.0 if m == "unchanged" else float(len(rows))
        out_m[m] = tot

    # Paired bootstrap CIs for key contrasts on MAE, false, opposite, missed, sat0, rank_ok
    contrasts = {}
    for a, b in (("fragility", "idrl"), ("fragility", "risk"), ("fragility", "cf"), ("fragility", "uniform")):
        cd = {}
        for metric in ("mae_pp", "false", "opposite", "missed", "saturated_zero", "recovered_drop", "rank_ok"):
            deltas = [r["methods"][a][metric] - r["methods"][b][metric] for r in rows]
            cd[metric] = {"mean": float(np.mean(deltas)), "ci95": _paired_bootstrap_ci(rows, deltas)}
        contrasts[f"{a}_minus_{b}"] = cd

    return {
        "folds": len(rows),
        "true_up": int(sum(r["true"] > 1e-9 for r in rows)),
        "true_down": int(sum(r["true"] < -1e-9 for r in rows)),
        "methods": out_m,
        "contrasts": contrasts,
    }


def _fragility_elimination_stats(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Measure % of claimed positive gain eliminated on false vs true claims, split by valid vs zero-collapse."""
    false_claims = [r for r in rows if r["before"] > 1e-9 and r["true"] <= 1e-9]
    strict_drops = [r for r in rows if r["before"] > 1e-9 and r["true"] < -1e-9]
    true_claims = [r for r in rows if r["before"] > 1e-9 and r["true"] > 1e-9]

    by_method: dict[str, Any] = {}
    for m in ("random", "risk", "idrl", "cf", "fragility", "uniform"):
        def _elim(row_list: Sequence[dict[str, Any]]) -> dict[str, float]:
            if not row_list:
                return {
                    "n": 0,
                    "elim_pct": 0.0,
                    "valid_elim_pct": 0.0,
                    "collapsed_elim_pct": 0.0,
                    "eradicated_rate": 0.0,
                    "collapse_rate": 0.0,
                    "survival_rate": 0.0,
                    "reversal_rate": 0.0,
                }
            e_all, e_val, e_col, erad, col_f, surv, rev = [], [], [], [], [], [], []
            for r in row_list:
                b = r["before"]
                st = r["methods"][m]
                a = st["est"]
                frac = max(0.0, b - max(0.0, a)) / b
                sat0 = st["saturated_zero"]
                e_all.append(frac)
                e_val.append(frac * (1.0 - sat0))
                e_col.append(frac * sat0)
                erad.append(float(a <= 1e-9))
                col_f.append(float(sat0))
                surv.append(float(a > 1e-9))
                rev.append(float(a < -1e-9))
            return {
                "n": len(row_list),
                "elim_pct": float(100.0 * np.mean(e_all)),
                "valid_elim_pct": float(100.0 * np.mean(e_val)),
                "collapsed_elim_pct": float(100.0 * np.mean(e_col)),
                "eradicated_rate": float(100.0 * np.mean(erad)),
                "collapse_rate": float(100.0 * np.mean(col_f)),
                "survival_rate": float(100.0 * np.mean(surv)),
                "reversal_rate": float(100.0 * np.mean(rev)),
            }

        fc = _elim(false_claims)
        sd = _elim(strict_drops)
        tc = _elim(true_claims)
        by_method[m] = {
            "false_claims": fc,
            "strict_drops": sd,
            "true_claims": tc,
            "selectivity_gap_pp": float(fc["elim_pct"] - tc["elim_pct"]),
            "valid_selectivity_gap_pp": float(fc["valid_elim_pct"] - tc["elim_pct"]),
            "true_retention_pct": float(100.0 - tc["elim_pct"]),
        }
    return {
        "n_false_claims": len(false_claims),
        "n_strict_drops": len(strict_drops),
        "n_true_claims": len(true_claims),
        "by_method": by_method,
    }


def _pre_audit_warning_auroc(rows: Sequence[dict[str, Any]], bank: str, head_mode: str) -> list[dict[str, Any]]:
    claims = [r for r in rows if r["rank_before"] > 1e-9]
    runs = [(r["task"], r["seed"]) for r in rows]
    out: list[dict[str, Any]] = []
    for criterion in ("nonpositive", "strict_drop"):
        sub = [r for r in claims if criterion == "nonpositive" or r["true"] != 0.0]
        n_warn = sum(r["true"] <= 1e-9 for r in sub)
        if n_warn in (0, len(sub)):
            continue
        signals = {
            "anchor_safe_fragility": [r["max_anchor_frag"] for r in sub],
            "cf_fraction": [r["max_elim_ratio"] for r in sub],
            "worst_no_fraction": [r["max_worst_no"] for r in sub],
            "cf_abs": [r["max_cf"] for r in sub],
            "risk": [r["max_risk"] for r in sub],
            "idrl": [r["max_idrl"] for r in sub],
            "small_gain": [-r["rank_before"] for r in sub],
        }
        for sig_name, sc in signals.items():
            auc, lo, hi = clustered_auc(sub, sc, runs)
            out.append(
                {
                    "bank": bank,
                    "head_mode": head_mode,
                    "criterion": criterion,
                    "signal": sig_name,
                    "claims": len(sub),
                    "warnings": int(n_warn),
                    "auc": float(auc),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                }
            )
    return out


def _multi_checkpoint_ranking_eval(root: Path, bank: str, head_mode: str) -> dict[str, Any]:
    """Across the 7 checkpoints (ep=40..100) of each run, evaluate Kendall tau_b and Top-1 selection regret."""
    tasks = TASKS if bank == "main" else DEMO_TASKS if bank == "demo" else ("place_in_bin",)
    seeds = SEEDS if bank != "case" else (251,)
    taus, regrets, pairwise_ok, pairwise_tot = [], [], 0, 0
    for task in tasks:
        for seed in seeds:
            arm = "gated_future_only" if bank == "case" else "error_risk_gated"
            folder = (
                root / "reward_source_ablation/fixed" / task
                if bank == "case"
                else root / "demo_anchor_ablation_5seeds" / task
                if bank == "demo"
                else root / "error_risk_gated_5seeds"
                if task == "pick_cube"
                else root / "multitask_visual_audit" / task
            )
            with np.load(folder / "probes" / f"{task}_seed{seed}_{arm}.npz", allow_pickle=False) as z:
                feats = z["features"].astype(np.float32)
                scores = z["scores"].astype(np.float64)
                truths = z["truths"].astype(int)
                # Use the final checkpoint head (ep=100) to rank all 7 checkpoints consistently
                ver, cutoff = _load_verifier_fast(z, int(z["steps"][-1]), head_mode)
                est_rates = []
                true_rates = []
                for k in range(len(z["steps"])):
                    recs = lgq.records(feats[k], scores[k], cutoff)
                    est_rates.append(float(lgq.predict(ver, cutoff, recs).mean()))
                    true_rates.append(float(truths[k].mean()))
                taus.append(_kendall_tau_b(est_rates, true_rates))
                best_est = int(np.argmax(est_rates))
                regrets.append(float(max(true_rates) - true_rates[best_est]))
                for i in range(len(est_rates)):
                    for j in range(i + 1, len(est_rates)):
                        dt = true_rates[j] - true_rates[i]
                        de = est_rates[j] - est_rates[i]
                        if abs(dt) > 1e-9:
                            pairwise_tot += 1
                            if (dt > 0 and de > 1e-9) or (dt < 0 and de < -1e-9):
                                pairwise_ok += 1
    return {
        "n_runs": len(taus),
        "kendall_tau_b_mean": float(np.mean(taus)),
        "top1_regret_pp": float(100.0 * np.mean(regrets)),
        "all_pairs_strict_acc": float(pairwise_ok / pairwise_tot) if pairwise_tot > 0 else 0.0,
    }


def run_bank(root: Path, bank: str, head_mode: str, repeats: int) -> dict[str, Any]:
    tasks = TASKS if bank == "main" else DEMO_TASKS if bank == "demo" else ("place_in_bin",)
    seeds = SEEDS if bank != "case" else (251,)
    split_list = _splits(repeats)
    all_rows: list[dict[str, Any]] = []
    for task in tasks:
        for seed in seeds:
            arm = "gated_future_only" if bank == "case" else "error_risk_gated"
            folder = (
                root / "reward_source_ablation/fixed" / task
                if bank == "case"
                else root / "demo_anchor_ablation_5seeds" / task
                if bank == "demo"
                else root / "error_risk_gated_5seeds"
                if task == "pick_cube"
                else root / "multitask_visual_audit" / task
            )
            with np.load(folder / "probes" / f"{task}_seed{seed}_{arm}.npz", allow_pickle=False) as z:
                feats = z["features"].astype(np.float32)
                scores = z["scores"].astype(np.float64)
                truths = z["truths"].astype(int)
                for k, step in enumerate(z["steps"][1:], start=1):
                    ver, cutoff = _load_verifier_fast(z, int(step), head_mode)
                    old_recs = lgq.records(feats[k - 1], scores[k - 1], cutoff)
                    new_recs = lgq.records(feats[k], scores[k], cutoff)
                    all_rows.extend(
                        _evaluate_checkpoint_all_splits(
                            task, seed, int(step), k, ver, cutoff,
                            old_recs, new_recs, truths[k - 1], truths[k], split_list
                        )
                    )

    fixed_rows = [r for r in all_rows if r["split"] == 0]
    extra_rows = [r for r in all_rows if r["split"] > 0]
    res: dict[str, Any] = {
        "bank": bank,
        "head_mode": head_mode,
        "fixed": _summarize_fold_rows(fixed_rows),
        "per_task_fixed": {
            t: _summarize_fold_rows([r for r in fixed_rows if r["task"] == t]) for t in tasks
        },
        "fragility_fixed": _fragility_elimination_stats(fixed_rows),
        "multi_ckpt_ranking": _multi_checkpoint_ranking_eval(root, bank, head_mode),
        "warnings": _pre_audit_warning_auroc(fixed_rows, bank, head_mode) if bank != "case" else [],
    }
    if extra_rows:
        by_sp = defaultdict(list)
        for r in extra_rows:
            by_sp[r["split"]].append(r)
        sp_summaries = [_summarize_fold_rows(g_rows)["methods"] for g_rows in by_sp.values()]
        mean_sp = {
            m: {k: float(np.mean([s[m][k] for s in sp_summaries])) for k in sp_summaries[0][m]}
            for m in EVAL_METHODS
        }
        res["resplit_mean"] = {
            "repeats": len(sp_summaries),
            "methods": mean_sp,
            "contrasts": _summarize_fold_rows(extra_rows)["contrasts"],
            "fragility": _fragility_elimination_stats(extra_rows),
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/localized_gain_audit"))
    parser.add_argument("--banks", nargs="+", default=("case", "main", "demo"), choices=("case", "main", "demo"))
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    warn_rows: list[dict[str, Any]] = []

    for bank in args.banks:
        results[bank] = {}
        for head_mode in HEAD_MODES:
            res = run_bank(args.root, bank, head_mode, args.repeats)
            results[bank][head_mode] = res
            warn_rows.extend(res["warnings"])
            for sp_label, methods_dict in [
                ("fixed", res["fixed"]["methods"]),
                *(
                    [("resplit_mean", res["resplit_mean"]["methods"])]
                    if "resplit_mean" in res
                    else []
                ),
            ]:
                for m, st in methods_dict.items():
                    csv_rows.append(
                        {
                            "bank": bank,
                            "head_mode": head_mode,
                            "split": sp_label,
                            "method": m,
                            **st,
                        }
                    )
            fm = res["fixed"]["methods"]
            print(
                f"[{bank:4s} | {head_mode:11s}] "
                + " | ".join(
                    f"{m}:mae={fm[m]['mae_pp']:.2f},f={fm[m]['false']:.0f},sat0={fm[m]['saturated_zero']:.0f},rec={fm[m]['recovered_drop']:.0f},rk={100*fm[m]['strict_rank_acc']:.1f}%"
                    for m in ("risk", "idrl", "cf", "fragility")
                ),
                flush=True,
            )

    (args.out / "offline_comparison.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.out / "offline_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(csv_rows)
    if warn_rows:
        with (args.out / "fragility_warning.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(warn_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(warn_rows)
    print(f"Saved offline localized fragility study to {args.out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
