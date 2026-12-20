"""Unified offline RoboRewardBench all-13 rigor ablation for Issues 1, 2, 3, and 6."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
PPL_DIR = EXP_DIR / "benchmarks" / "ppl_ablation"
for d in (SCRIPT_DIR, PPL_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from eval_offline_ppl_all13 import _init_anchor_cov, compute_auroc  # noqa: E402
from eval_real_5tasks import ReplayArray, clf_metrics  # noqa: E402
from eval_real_all13 import ALL13_TASKS, extract_features_all13, prepare_all13  # noqa: E402
from pilot import grouped_split  # noqa: E402

from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score  # noqa: E402
from cover.ood_ppl import binary_ppl  # noqa: E402
from cover.paths import PPL_LOGITS_PATH, RESULTS_DIR, ROBOREWARD_ALL13_CACHE  # noqa: E402

ALL_ARMS: dict[str, dict | None] = {
    "raw_vlm": None,
    "cover_v3_linear": {"kernel": "linear"},
    "cover_v3_loo_linear": {"kernel": "linear", "conformal_mode": "loo"},
    "gate_linear": {
        "kernel": "linear",
        "residual_prior_weight": 0.0,
        "do_no_harm_gate": True,
        "gate_allows_restore": True,
    },
    "gate_ipw_linear": {
        "kernel": "linear",
        "residual_prior_weight": 0.0,
        "do_no_harm_gate": True,
        "gate_use_ipw": True,
        "gate_allows_restore": True,
    },
    "gate_loo_linear": {
        "kernel": "linear",
        "residual_prior_weight": 0.0,
        "do_no_harm_gate": True,
        "conformal_mode": "loo",
        "gate_allows_restore": True,
    },
    "gate_ipw_loo_linear": {
        "kernel": "linear",
        "residual_prior_weight": 0.0,
        "do_no_harm_gate": True,
        "gate_use_ipw": True,
        "conformal_mode": "loo",
        "gate_allows_restore": True,
    },
    "gate_ipw_loo_negprox_linear": {
        "kernel": "linear",
        "residual_prior_weight": 0.0,
        "do_no_harm_gate": True,
        "gate_use_ipw": True,
        "conformal_mode": "loo",
        "neg_proximity_revoke": True,
        "gate_allows_restore": True,
    },
    "gate_ipw_loo_rbf": {
        "kernel": "rbf",
        "residual_prior_weight": 0.0,
        "do_no_harm_gate": True,
        "gate_use_ipw": True,
        "conformal_mode": "loo",
        "gate_allows_restore": True,
    },
}

EXP_A_ARMS = (
    "raw_vlm",
    "cover_v3_linear",
    "gate_linear",
    "gate_ipw_loo_linear",
    "gate_ipw_loo_negprox_linear",
)
EXP_B_ARMS = tuple(ALL_ARMS.keys())
EXP_CD_ARMS = (
    "raw_vlm",
    "cover_v3_linear",
    "gate_linear",
    "gate_ipw_linear",
    "gate_loo_linear",
    "gate_ipw_loo_linear",
    "gate_ipw_loo_negprox_linear",
)

ORDINAL_STRESS_LEVELS = (
    ("nm_r4_p60", frozenset({4}), 0.60, 0.98),
    ("nm_r4_p85", frozenset({4}), 0.85, 0.98),
    ("nm_r4_p100", frozenset({4}), 1.00, 0.98),
    ("prog_r34_p85", frozenset({3, 4}), 0.85, 0.98),
)
REAL_THRESHOLD_DELTAS = (-0.6, -0.3, 0.0, 0.2, 0.5)


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, np.maximum(norms, 1e-12), dtype=np.float32)


def _purify_replay_arm(cov: DualSpeedCoVeR, rep: ReplayArray) -> int:
    q_conf = cov.conformal_threshold(alpha=0.05)
    guarded = cov.uses_guarded_mode()
    nov_thr = cov.effective_novelty_threshold() if not guarded else 0.0
    revoked = 0
    for term in cov.terminals.values():
        old = float(rep.rewards[term.index])
        if term.confirmed_label is not None:
            new_r = float(term.confirmed_label)
        elif cov.head.alphas is None:
            continue
        elif guarded:
            pred, _, _ = cov.predict_verified(
                term.feature,
                vlm_prior=term.vlm_prior,
                vlm_positive=term.vlm_positive,
                q_conf=q_conf,
                allow_restore=False,
            )
            new_r = float(pred)
        else:
            mean, std, nov = cov.head.predict(term.feature)
            pess = mean - cov.lcb_beta * std
            new_r = 0.0 if (nov > nov_thr or pess <= q_conf) else old

        if old >= 0.5 and new_r < 0.5:
            rep.rewards[term.index] = new_r
            revoked += 1
        elif term.confirmed_label == 1 and old < 0.5:
            rep.rewards[term.index] = 1.0
    return revoked


def _predict_held_arm(cov: DualSpeedCoVeR, feat: np.ndarray, score: float, threshold: float, *, q_conf: float) -> bool:
    if cov.uses_guarded_mode():
        pred, _, _ = cov.predict_verified(feat, score, threshold, q_conf=q_conf, allow_restore=None)
        return bool(pred)
    if cov.head.alphas is None or cov.n_neg < 3:
        return bool(cov.propose(feat, score, threshold)[0])
    mean, std, nov = cov.head.predict(feat)
    return bool((mean - cov.lcb_beta * std) > q_conf and nov <= cov.effective_novelty_threshold())


def run_single_split_arm_rigor(
    *,
    arm: str,
    arm_kw: dict | None,
    anchors: list[int],
    order: np.ndarray,
    held: list[int],
    eff_budget: int,
    F_mat: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    near_mask: np.ndarray,
    prog_mask: np.ndarray,
    threshold: float,
    radius: float,
    seed: int,
    rng_stream: np.random.Generator,
) -> dict:
    rep = ReplayArray(len(order))
    iss = np.zeros(len(order), dtype=bool)
    queries = hist_q = revoked = 0
    gate_active = 0.0
    q_conf_final = 0.0
    q_conf_nonzero = 0.0
    ess_final = 0.0
    n_audited_final = 0.0

    if arm == "raw_vlm":
        for t, idx in enumerate(order):
            r = int(scores[idx] > threshold)
            rep.rewards[t] = r
            iss[t] = bool(r)
        h_pred = np.array([scores[i] > threshold for i in held], dtype=bool)
    else:
        assert arm_kw is not None
        cov = DualSpeedCoVeR(radius, 0.1, seed=seed, **arm_kw)
        for a_idx in anchors:
            sc_a = float(scores[a_idx])
            a_prior = vlm_prior_from_score(sc_a, threshold, scale=cov.prior_scale)
            cov.add_label(
                F_mat[a_idx],
                1,
                vlm_prior=a_prior,
                vlm_positive=(sc_a > threshold),
                is_anchor=True,
                audit_prob=1.0,
            )

        hist_interval = max(2, len(order) // max(1, eff_budget // 2))
        hist_floor = 1.0 / hist_interval
        for t, idx in enumerate(order):
            sc = float(scores[idx])
            vlm_pos = sc > threshold
            prior = vlm_prior_from_score(sc, threshold, scale=cov.prior_scale)
            pr, prob, _ = cov.propose(F_mat[idx], sc, threshold)
            conf = None
            want_cur = prob >= 0.99 or (pr == 1 and rng_stream.random() < prob)
            cur_prob = 1.0 if prob >= 0.99 else max(float(prob), hist_floor)
            if queries < eff_budget and want_cur:
                queries += 1
                conf = int(labels[idx])
                cov.add_label(
                    F_mat[idx],
                    conf,
                    hard=(pr != conf),
                    vlm_prior=prior,
                    vlm_positive=vlm_pos,
                    is_anchor=False,
                    audit_prob=cur_prob,
                )
                pr = conf
                revoked += _purify_replay_arm(cov, rep)
            elif queries < eff_budget and (t % hist_interval == 0):
                cand = cov.history_candidate(rep)
                if cand is not None:
                    queries += 1
                    hist_q += 1
                    hist_prob = max(float(cand.audit_prob), hist_floor)
                    cov.confirm_history(cand, int(labels[order[cand.index]]), audit_prob=hist_prob)
                    revoked += _purify_replay_arm(cov, rep)
            rep.rewards[t] = pr
            rem_prob = cur_prob if conf is not None else (float(prob) if prob > 0.0 else hist_floor)
            cov.remember(t, F_mat[idx], vlm_pos, conf, vlm_prior=prior, audit_prob=rem_prob)
            iss[t] = bool(pr)

        q_conf_final = float(cov.conformal_threshold(alpha=0.05))
        q_conf_nonzero = 1.0 if q_conf_final > 1e-9 else 0.0
        h_pred = np.array(
            [_predict_held_arm(cov, F_mat[i], float(scores[i]), threshold, q_conf=q_conf_final) for i in held],
            dtype=bool,
        )
        act, g_info = cov.is_override_active()
        gate_active = 1.0 if act else 0.0
        ess_final = float(g_info.get("ess", 0.0))
        n_audited_final = float(g_info.get("n_audited", 0))

    m_iss = clf_metrics(iss, labels[order])
    m_rep = clf_metrics(rep.rewards >= 0.5, labels[order])
    m_hld = clf_metrics(h_pred, labels[held])
    h_prec = float(m_hld["tp"] / max(1, m_hld["tp"] + m_hld["fp"])) if (m_hld["tp"] + m_hld["fp"]) > 0 else 0.0
    h_rec = float(m_hld["tp"] / max(1, m_hld["true_pos"]))
    r_rec = float(m_rep["tp"] / max(1, m_rep["true_pos"]))
    nm_fp = float((h_pred & near_mask[held]).sum())
    nm_cnt = float(near_mask[held].sum())
    prog_fp = float((h_pred & prog_mask[held]).sum())
    prog_cnt = float(prog_mask[held].sum())

    return {
        "queries": float(queries),
        "history_queries": float(hist_q),
        "gate_active_rate": float(gate_active),
        "ess_mean": float(ess_final),
        "n_audited_mean": float(n_audited_final),
        "q_conf_mean": float(q_conf_final),
        "q_conf_nonzero_rate": float(q_conf_nonzero),
        "revoked": float(revoked),
        "issued_fp": float(m_iss["fp"]),
        "replay_fp": float(m_rep["fp"]),
        "replay_tp": float(m_rep["tp"]),
        "replay_recall": r_rec,
        "holdout_acc": float(m_hld["acc"]),
        "holdout_f1": float(m_hld["f1"]),
        "holdout_precision": h_prec,
        "holdout_recall": h_rec,
        "holdout_fp": float(m_hld["fp"]),
        "holdout_near_miss_fp": nm_fp,
        "holdout_near_miss_count": nm_cnt,
        "holdout_prog_r34_fp": prog_fp,
        "holdout_prog_r34_count": prog_cnt,
    }


def _aggregate_rows_rigor(raw_rows: list[dict], arms_order: list[str], *, task_subset: set[str] | None = None) -> tuple[dict, dict]:
    filtered = raw_rows if task_subset is None else [r for r in raw_rows if r["task"] in task_subset]
    keys = (
        "queries",
        "gate_active_rate",
        "ess_mean",
        "q_conf_mean",
        "q_conf_nonzero_rate",
        "issued_fp",
        "replay_fp",
        "replay_tp",
        "replay_recall",
        "holdout_acc",
        "holdout_f1",
        "holdout_precision",
        "holdout_recall",
        "holdout_fp",
        "holdout_near_miss_fp",
    )
    by_task_arm: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for r in filtered:
        by_task_arm[(r["task"], r["arm"])].append(r)
        by_arm[r["arm"]].append(r)

    per_task: dict[str, dict] = defaultdict(dict)
    tasks = sorted({r["task"] for r in filtered})
    for t in tasks:
        for arm in arms_order:
            grp = by_task_arm[(t, arm)]
            ent = {k: float(np.mean([x[k] for x in grp])) for k in keys}
            nm_tot = float(sum(x["holdout_near_miss_count"] for x in grp))
            pr_tot = float(sum(x["holdout_prog_r34_count"] for x in grp))
            ent["nm_r4_fp_rate"] = float(sum(x["holdout_near_miss_fp"] for x in grp) / nm_tot) if nm_tot > 0 else None
            ent["prog_r34_fp_rate"] = float(sum(x["holdout_prog_r34_fp"] for x in grp) / pr_tot) if pr_tot > 0 else None
            per_task[t][arm] = ent

    agg: dict[str, dict] = {}
    tol = 1e-4
    for arm in arms_order:
        grp = by_arm[arm]
        entry = {k: float(np.mean([x[k] for x in grp])) for k in keys}
        nm_tot = float(sum(x["holdout_near_miss_count"] for x in grp))
        pr_tot = float(sum(x["holdout_prog_r34_count"] for x in grp))
        entry["nm_r4_fp_rate"] = float(sum(x["holdout_near_miss_fp"] for x in grp) / nm_tot) if nm_tot > 0 else None
        entry["prog_r34_fp_rate"] = float(sum(x["holdout_prog_r34_fp"] for x in grp) / pr_tot) if pr_tot > 0 else None
        entry["tasks_acc_below_raw"] = int(
            sum(1 for t in tasks if per_task[t][arm]["holdout_acc"] < per_task[t]["raw_vlm"]["holdout_acc"] - tol)
        )
        entry["tasks_f1_below_raw"] = int(
            sum(1 for t in tasks if per_task[t][arm]["holdout_f1"] < per_task[t]["raw_vlm"]["holdout_f1"] - tol)
        )
        entry["tasks_rec_below_raw"] = int(
            sum(1 for t in tasks if per_task[t][arm]["holdout_recall"] < per_task[t]["raw_vlm"]["holdout_recall"] - tol)
        )
        entry["worst_task_acc_delta"] = float(
            min(per_task[t][arm]["holdout_acc"] - per_task[t]["raw_vlm"]["holdout_acc"] for t in tasks)
        )
        agg[arm] = entry
    return agg, dict(per_task)


def run_cold_start_ood_auroc(
    rows: list[dict],
    backends: dict[str, np.ndarray],
    scores: np.ndarray,
    logit_data: dict[str, np.ndarray],
) -> dict:
    labels = np.array([r["reward"] == 5 for r in rows], dtype=bool)
    z_diff = logit_data["z_diff"]
    ppl_bin = logit_data["ppl_bin"]

    eval_idx: list[int] = []
    raw_preds: list[bool] = []
    ood_by_bb: dict[str, list[float]] = {bb: [] for bb in backends}
    dnorm_by_bb: dict[str, list[float]] = {bb: [] for bb in backends}

    for src in sorted(ALL13_TASKS):
        indices = [i for i, r in enumerate(rows) if r["source"] == src]
        anchors, stream, held = grouped_split(rows, indices)
        thr = float(np.nextafter(scores[anchors].min(), -np.inf))

        covs = {bb: _init_anchor_cov(mat, anchors) for bb, mat in backends.items()}
        nov_thrs = {bb: covs[bb].effective_novelty_threshold() for bb in backends}

        for idx in stream + held:
            eval_idx.append(idx)
            raw_preds.append(bool(scores[idx] > thr))
            for bb, mat in backends.items():
                _, _, nov = covs[bb].head.predict(mat[idx])
                dn = max(0.0, float(nov) / max(nov_thrs[bb], 1e-6))
                dnorm_by_bb[bb].append(dn)
                ood_by_bb[bb].append(binary_ppl(float(z_diff[idx]), temperature=1.0 + 4.0 * dn))

    eval_arr = np.asarray(eval_idx, dtype=int)
    raw_arr = np.asarray(raw_preds, dtype=bool)
    truth_arr = labels[eval_arr]
    err_target = raw_arr != truth_arr
    pos_mask = raw_arr
    fp_among_pos = ~truth_arr[pos_mask]

    out = {
        "num_eval_videos": int(len(eval_arr)),
        "all_err_raw_ppl_bin": compute_auroc(ppl_bin[eval_arr], err_target),
        "all_err_neg_abs_z_diff": compute_auroc(-np.abs(z_diff[eval_arr]), err_target),
        "pos_fp_raw_ppl_bin": compute_auroc(ppl_bin[eval_arr][pos_mask], fp_among_pos),
        "backends": {},
    }
    for bb in backends:
        ood_arr = np.asarray(ood_by_bb[bb], dtype=np.float64)
        dn_arr = np.asarray(dnorm_by_bb[bb], dtype=np.float64)
        out["backends"][bb] = {
            "dim": int(backends[bb].shape[1]),
            "all_err_cold_ood_ppl": compute_auroc(ood_arr, err_target),
            "all_err_cold_dnorm": compute_auroc(dn_arr, err_target),
            "pos_fp_cold_ood_ppl": compute_auroc(ood_arr[pos_mask], fp_among_pos),
            "pos_fp_cold_dnorm": compute_auroc(dn_arr[pos_mask], fp_among_pos),
        }
    return out


def _run_config_arms(
    *,
    rows: list[dict],
    F_mat: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    near_mask: np.ndarray,
    prog_mask: np.ndarray,
    budget: int,
    arms_order: tuple[str, ...],
    threshold_delta: float = 0.0,
) -> tuple[dict, dict, list[dict]]:
    raw_rows: list[dict] = []
    for src, (tname, _) in sorted(ALL13_TASKS.items()):
        indices = [i for i, r in enumerate(rows) if r["source"] == src]
        anchors, stream, held = grouped_split(rows, indices)
        threshold = float(np.nextafter(scores[anchors].min(), -np.inf)) + float(threshold_delta)
        e = F_mat[anchors]
        dmat = np.maximum(0.0, 1.0 - e @ e.T)
        np.fill_diagonal(dmat, np.inf)
        radius = float(np.median(dmat.min(axis=1)) / 2.0)

        for seed in range(19, 29):
            rng_split = np.random.default_rng(seed)
            order = rng_split.permutation(stream)
            eff_budget = min(budget, len(order))
            _ = rng_split.choice(len(order), eff_budget, replace=False)

            for arm in arms_order:
                m = run_single_split_arm_rigor(
                    arm=arm,
                    arm_kw=ALL_ARMS[arm],
                    anchors=anchors,
                    order=order,
                    held=held,
                    eff_budget=eff_budget,
                    F_mat=F_mat,
                    scores=scores,
                    labels=labels,
                    near_mask=near_mask,
                    prog_mask=prog_mask,
                    threshold=threshold,
                    radius=radius,
                    seed=seed,
                    rng_stream=deepcopy(rng_split),
                )
                m["task"] = tname
                m["seed"] = seed
                m["arm"] = arm
                raw_rows.append(m)

    agg, per_task = _aggregate_rows_rigor(raw_rows, list(arms_order))
    return agg, per_task, raw_rows


def _select_qwen_backend(exp_a: dict, cold_auroc: dict) -> tuple[str, dict]:
    candidates = ("qwen_visual", "qwen_llm_hidden", "qwen_visual_llm")
    rows_cmp = []
    for bb in candidates:
        b16 = exp_a[f"{bb}_B16"]["aggregate"]
        rows_cmp.append(
            {
                "backend": bb,
                "b16_gate_ipw_loo_f1": float(b16["gate_ipw_loo_linear"]["holdout_f1"]),
                "b16_gate_linear_f1": float(b16["gate_linear"]["holdout_f1"]),
                "b16_gate_ipw_loo_acc": float(b16["gate_ipw_loo_linear"]["holdout_acc"]),
                "b16_gate_ipw_loo_nm_fp": float(b16["gate_ipw_loo_linear"]["holdout_near_miss_fp"]),
                "cold_pos_fp_ood_auroc": float(cold_auroc["backends"][bb]["pos_fp_cold_ood_ppl"]),
            }
        )
    best_primary = max(r["b16_gate_ipw_loo_f1"] for r in rows_cmp)
    shortlisted = [r for r in rows_cmp if best_primary - r["b16_gate_ipw_loo_f1"] <= 0.002]
    chosen = max(
        shortlisted,
        key=lambda r: (
            r["b16_gate_linear_f1"],
            r["b16_gate_ipw_loo_acc"],
            -r["b16_gate_ipw_loo_nm_fp"],
            r["cold_pos_fp_ood_auroc"],
        ),
    )
    return chosen["backend"], {"candidates": rows_cmp, "selected": chosen["backend"]}


def _run_ordinal_stress_for_backend(
    rows: list[dict],
    F_mat: np.ndarray,
    labels: np.ndarray,
    ratings: np.ndarray,
    near_mask: np.ndarray,
    prog_mask: np.ndarray,
) -> dict:
    task_list = sorted(ALL13_TASKS.items(), key=lambda kv: kv[1][0])
    r4_tasks = {tname for src, (tname, _) in task_list if any(r["source"] == src and r["reward"] == 4 for r in rows)}
    out: dict[str, dict] = {}

    for lvl_name, target_ratings, target_fp_rate, non_target_acc in ORDINAL_STRESS_LEVELS:
        lvl_rows: list[dict] = []
        for t_idx, (src, (tname, _)) in enumerate(task_list):
            indices = [i for i, r in enumerate(rows) if r["source"] == src]
            anchors, stream, held = grouped_split(rows, indices)
            e = F_mat[anchors]
            dmat = np.maximum(0.0, 1.0 - e @ e.T)
            np.fill_diagonal(dmat, np.inf)
            radius = float(np.median(dmat.min(axis=1)) / 2.0)

            for seed in range(19, 29):
                rng_split = np.random.default_rng(seed)
                order = rng_split.permutation(stream)
                eff_budget = min(16, len(order))
                _ = rng_split.choice(len(order), eff_budget, replace=False)

                rng_syn = np.random.default_rng(seed * 10007 + sum(ord(c) for c in lvl_name) * 131 + t_idx)
                syn_scores = np.zeros(len(rows), dtype=np.float64)
                for a_idx in anchors:
                    syn_scores[a_idx] = float(rng_syn.uniform(0.4, 1.6))
                for idx in list(stream) + list(held):
                    mag = float(rng_syn.uniform(0.4, 1.6))
                    if int(ratings[idx]) in target_ratings:
                        pred_lbl = rng_syn.random() < target_fp_rate
                    else:
                        flip = rng_syn.random() >= non_target_acc
                        pred_lbl = (not bool(labels[idx])) if flip else bool(labels[idx])
                    syn_scores[idx] = mag if pred_lbl else -mag

                for arm in EXP_CD_ARMS:
                    m = run_single_split_arm_rigor(
                        arm=arm,
                        arm_kw=ALL_ARMS[arm],
                        anchors=anchors,
                        order=order,
                        held=held,
                        eff_budget=eff_budget,
                        F_mat=F_mat,
                        scores=syn_scores,
                        labels=labels,
                        near_mask=near_mask,
                        prog_mask=prog_mask,
                        threshold=0.0,
                        radius=radius,
                        seed=seed,
                        rng_stream=deepcopy(rng_split),
                    )
                    m["task"] = tname
                    m["seed"] = seed
                    m["arm"] = arm
                    lvl_rows.append(m)

        agg13, _ = _aggregate_rows_rigor(lvl_rows, list(EXP_CD_ARMS))
        agg_r4, _ = _aggregate_rows_rigor(lvl_rows, list(EXP_CD_ARMS), task_subset=r4_tasks)
        out[lvl_name] = {
            "synthetic": True,
            "target_ratings": sorted(target_ratings),
            "target_fp_rate": target_fp_rate,
            "non_target_acc": non_target_acc,
            "tasks_with_r4": sorted(r4_tasks),
            "aggregate_all13": agg13,
            "aggregate_with_r4_11tasks": agg_r4,
        }
    return out


def _run_threshold_sweep_for_backend(
    rows: list[dict],
    F_mat: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    near_mask: np.ndarray,
    prog_mask: np.ndarray,
) -> dict:
    out: dict[str, dict] = {}
    for delta in REAL_THRESHOLD_DELTAS:
        key = f"delta_{delta:+.1f}".replace("+", "p").replace("-", "m").replace(".", "_")
        agg, _per_task, _ = _run_config_arms(
            rows=rows,
            F_mat=F_mat,
            scores=scores,
            labels=labels,
            near_mask=near_mask,
            prog_mask=prog_mask,
            budget=16,
            arms_order=EXP_CD_ARMS,
            threshold_delta=delta,
        )
        out[key] = {"synthetic": False, "delta": float(delta), "aggregate": agg}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROBOREWARD_ALL13_CACHE)
    parser.add_argument("--logits-path", type=Path, default=PPL_LOGITS_PATH)
    parser.add_argument(
        "--llm-hidden-path",
        type=Path,
        default=RESULTS_DIR / "vlm_rigor_ablation" / "qwen_llm_hidden_all13.npz",
    )
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "vlm_rigor_ablation")
    args = parser.parse_args()

    rows = prepare_all13(args.cache_dir)
    feat_data = extract_features_all13(args.cache_dir, rows)
    with np.load(args.logits_path, allow_pickle=False) as f:
        logit_data = {k: f[k] for k in f.files}
    with np.load(args.llm_hidden_path, allow_pickle=False) as f:
        hid_raw = np.asarray(f["llm_hidden"], dtype=np.float32)

    scores = np.asarray(feat_data["scores"], dtype=np.float64)
    f_dino = _normalize_rows(feat_data["dinov2"])
    f_qvis = _normalize_rows(feat_data["qwen_vl"])
    f_qhid = _normalize_rows(hid_raw)
    f_qboth = _normalize_rows(np.concatenate([f_qvis, f_qhid], axis=1))

    backends = {
        "dinov2": f_dino,
        "qwen_visual": f_qvis,
        "qwen_llm_hidden": f_qhid,
        "qwen_visual_llm": f_qboth,
    }
    for name, mat in backends.items():
        assert mat.shape[0] == len(rows) and np.isfinite(mat).all(), f"Invalid matrix for {name}"

    labels = np.array([r["reward"] == 5 for r in rows], dtype=bool)
    ratings = np.array([int(r["reward"]) for r in rows], dtype=np.int64)
    near_mask = ratings == 4
    prog_mask = (ratings == 3) | (ratings == 4)

    # 1. Cold-start OOD-PPL AUROC across all 4 representations
    cold_auroc = run_cold_start_ood_auroc(rows, backends, scores, logit_data)
    print("\n=== Cold-Start OOD-PPL Error-Detection AUROC (609 non-anchor real videos) ===", flush=True)
    print(
        f"  raw_ppl_bin: all_err={cold_auroc['all_err_raw_ppl_bin']:.4f} pos_fp={cold_auroc['pos_fp_raw_ppl_bin']:.4f}",
        flush=True,
    )
    for bb, st in cold_auroc["backends"].items():
        print(
            f"  {bb:16s} (d={st['dim']:5d}) | pos_fp_ood_ppl={st['pos_fp_cold_ood_ppl']:.4f} "
            f"all_err_ood_ppl={st['all_err_cold_ood_ppl']:.4f} | pos_fp_dnorm={st['pos_fp_cold_dnorm']:.4f}",
            flush=True,
        )

    # 2. Exp A: Representation comparison (all 4 backends x B in {8, 16})
    exp_a: dict[str, dict] = {}
    for bb in ("dinov2", "qwen_visual", "qwen_llm_hidden", "qwen_visual_llm"):
        for budget in (8, 16):
            agg, per_task, _ = _run_config_arms(
                rows=rows,
                F_mat=backends[bb],
                scores=scores,
                labels=labels,
                near_mask=near_mask,
                prog_mask=prog_mask,
                budget=budget,
                arms_order=EXP_A_ARMS,
            )
            exp_a[f"{bb}_B{budget}"] = {"aggregate": agg, "per_task": per_task}
            print(f"\n=== Exp A: {bb} (B={budget}) ===", flush=True)
            for arm in EXP_A_ARMS:
                v = agg[arm]
                print(
                    f"  {arm:28s} | gate={v['gate_active_rate']*100:4.0f}% ess={v['ess_mean']:4.1f} "
                    f"q_conf={v['q_conf_mean']:.3f}({v['q_conf_nonzero_rate']*100:3.0f}%) | "
                    f"hAcc={v['holdout_acc']:.3f} hF1={v['holdout_f1']:.3f} hRec={v['holdout_recall']:.3f} "
                    f"hFP={v['holdout_fp']:4.1f} hNM={v['holdout_near_miss_fp']:.2f} | "
                    f"below={v['tasks_acc_below_raw']}/{v['tasks_f1_below_raw']}/{v['tasks_rec_below_raw']}",
                    flush=True,
                )

    selected_qwen, selector_info = _select_qwen_backend(exp_a, cold_auroc)
    print(f"\nSelected pure-Qwen backend: {selected_qwen} | {selector_info}", flush=True)

    eval_q_backends = ["qwen_visual"] if selected_qwen == "qwen_visual" else ["qwen_visual", selected_qwen]

    # 3. Exp B: IPW & LOO Conformal isolation
    exp_b: dict[str, dict] = {}
    for bb in eval_q_backends:
        for budget in (8, 16):
            agg, per_task, _ = _run_config_arms(
                rows=rows,
                F_mat=backends[bb],
                scores=scores,
                labels=labels,
                near_mask=near_mask,
                prog_mask=prog_mask,
                budget=budget,
                arms_order=EXP_B_ARMS,
            )
            exp_b[f"{bb}_B{budget}"] = {"aggregate": agg, "per_task": per_task}
            print(f"\n=== Exp B (IPW & LOO Conformal Isolation): {bb} (B={budget}) ===", flush=True)
            for arm in EXP_B_ARMS:
                v = agg[arm]
                print(
                    f"  {arm:28s} | gate={v['gate_active_rate']*100:4.0f}% ess={v['ess_mean']:4.1f} "
                    f"q_conf={v['q_conf_mean']:.3f}({v['q_conf_nonzero_rate']*100:3.0f}%) | "
                    f"hAcc={v['holdout_acc']:.3f} hF1={v['holdout_f1']:.3f} hRec={v['holdout_recall']:.3f} "
                    f"issFP={v['issued_fp']:4.1f} repFP={v['replay_fp']:4.1f} hNM={v['holdout_near_miss_fp']:.2f} | "
                    f"below={v['tasks_acc_below_raw']}/{v['tasks_f1_below_raw']}/{v['tasks_rec_below_raw']}",
                    flush=True,
                )

    # 4. Exp C: Synthetic ordinal near-miss correlated VLM stress test (B=16)
    exp_c: dict[str, dict] = {}
    for bb in eval_q_backends:
        res_c = _run_ordinal_stress_for_backend(rows, backends[bb], labels, ratings, near_mask, prog_mask)
        exp_c[bb] = res_c
        print(f"\n=== Exp C (SYNTHETIC Ordinal Near-Miss Correlated Stress, B=16): {bb} ===", flush=True)
        for lvl_name, lvl_blk in res_c.items():
            print(f"  Level {lvl_name}:", flush=True)
            for arm in EXP_CD_ARMS:
                v = lvl_blk["aggregate_all13"][arm]
                v11 = lvl_blk["aggregate_with_r4_11tasks"][arm]
                print(
                    f"    {arm:28s} | hAcc={v['holdout_acc']:.3f} hF1={v['holdout_f1']:.3f} hRec={v['holdout_recall']:.3f} "
                    f"nmFP={v['nm_r4_fp_rate']:.3f} (11t={v11['nm_r4_fp_rate']:.3f}) | "
                    f"gate={v['gate_active_rate']*100:4.0f}% belowAcc={v['tasks_acc_below_raw']:2d}/13 "
                    f"worstDelta={v['worst_task_acc_delta']:+.3f}",
                    flush=True,
                )

    # 5. Exp D: Real TOPReward threshold sweep (zero synthetic noise, B=16)
    exp_d: dict[str, dict] = {}
    for bb in eval_q_backends:
        res_d = _run_threshold_sweep_for_backend(rows, backends[bb], scores, labels, near_mask, prog_mask)
        exp_d[bb] = res_d
        print(f"\n=== Exp D (REAL TOPReward Threshold Sweep, zero noise, B=16): {bb} ===", flush=True)
        for key, blk in res_d.items():
            print(f"  Threshold delta={blk['delta']:+.1f} ({key}):", flush=True)
            for arm in EXP_CD_ARMS:
                v = blk["aggregate"][arm]
                print(
                    f"    {arm:28s} | hAcc={v['holdout_acc']:.3f} hF1={v['holdout_f1']:.3f} "
                    f"hPrec={v['holdout_precision']:.3f} hRec={v['holdout_recall']:.3f} hNM={v['holdout_near_miss_fp']:.2f} | "
                    f"gate={v['gate_active_rate']*100:4.0f}% q_conf={v['q_conf_mean']:.3f} "
                    f"belowAcc={v['tasks_acc_below_raw']:2d}/13",
                    flush=True,
                )

    payload = {
        "total_videos": len(rows),
        "num_tasks": len(ALL13_TASKS),
        "seeds": list(range(19, 29)),
        "selected_qwen_backend": selected_qwen,
        "qwen_backend_selection": selector_info,
        "cold_start_ood_ppl_auroc": cold_auroc,
        "exp_a_representation": exp_a,
        "exp_b_ipw_loo_isolation": exp_b,
        "exp_c_ordinal_nearmiss_stress": exp_c,
        "exp_d_real_topreward_threshold_sweep": exp_d,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    out_path = args.output / "summary.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
