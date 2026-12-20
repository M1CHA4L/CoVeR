"""Offline RoboRewardBench all-13 ablation for residual VLM prior, LOO do-no-harm gate, and negative-proximity revocation."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_real_5tasks import ReplayArray, clf_metrics  # noqa: E402
from eval_real_all13 import ALL13_TASKS, extract_features_all13, prepare_all13  # noqa: E402
from pilot import grouped_split  # noqa: E402

from cover.online_head_verify import DualSpeedCoVeR, vlm_prior_from_score  # noqa: E402
from cover.paths import RESULTS_DIR, ROBOREWARD_ALL13_CACHE  # noqa: E402

STEPWISE_ARMS: dict[str, dict | None] = {
    "raw_vlm": None,
    "cover_v3_linear": {"kernel": "linear"},
    "cover_v3_rbf": {"kernel": "rbf"},
    "resid_linear": {"kernel": "linear", "residual_prior_weight": 1.0},
    "resid_rbf": {"kernel": "rbf", "residual_prior_weight": 1.0},
    "resid_gate_linear": {"kernel": "linear", "residual_prior_weight": 1.0, "do_no_harm_gate": True},
    "resid_gate_rbf": {"kernel": "rbf", "residual_prior_weight": 1.0, "do_no_harm_gate": True},
    "full_linear": {
        "kernel": "linear",
        "residual_prior_weight": 1.0,
        "do_no_harm_gate": True,
        "neg_proximity_revoke": True,
    },
    "full_rbf": {
        "kernel": "rbf",
        "residual_prior_weight": 1.0,
        "do_no_harm_gate": True,
        "neg_proximity_revoke": True,
    },
}

STRESS_ARMS = (
    "raw_vlm",
    "cover_v3_linear",
    "cover_v3_rbf",
    "resid_gate_linear",
    "resid_gate_rbf",
    "full_linear",
    "full_rbf",
)

DECOUPLED_ARMS: dict[str, dict | None] = {
    "raw_vlm": None,
    "cover_v3_linear": {"kernel": "linear"},
    "cover_v3_rbf": {"kernel": "rbf"},
    "gate_linear": {
        "kernel": "linear",
        "residual_prior_weight": 0.0,
        "do_no_harm_gate": True,
        "gate_allows_restore": True,
    },
    "gate_rbf": {
        "kernel": "rbf",
        "residual_prior_weight": 0.0,
        "do_no_harm_gate": True,
        "gate_allows_restore": True,
    },
    "resid_gate_linear_norest": {
        "kernel": "linear",
        "residual_prior_weight": 1.0,
        "do_no_harm_gate": True,
        "gate_allows_restore": False,
    },
    "resid_gate_linear": {
        "kernel": "linear",
        "residual_prior_weight": 1.0,
        "do_no_harm_gate": True,
        "gate_allows_restore": True,
    },
    "resid_gate_rbf": {
        "kernel": "rbf",
        "residual_prior_weight": 1.0,
        "do_no_harm_gate": True,
        "gate_allows_restore": True,
    },
    "gate_negprox_linear": {
        "kernel": "linear",
        "residual_prior_weight": 0.0,
        "do_no_harm_gate": True,
        "neg_proximity_revoke": True,
        "gate_allows_restore": True,
    },
    "full_linear": {
        "kernel": "linear",
        "residual_prior_weight": 1.0,
        "do_no_harm_gate": True,
        "neg_proximity_revoke": True,
        "gate_allows_restore": True,
    },
    "full_rbf": {
        "kernel": "rbf",
        "residual_prior_weight": 1.0,
        "do_no_harm_gate": True,
        "neg_proximity_revoke": True,
        "gate_allows_restore": True,
    },
}

DECOUPLED_STRESS_ARMS = (
    "raw_vlm",
    "cover_v3_linear",
    "gate_linear",
    "gate_rbf",
    "resid_gate_linear",
    "resid_gate_rbf",
    "gate_negprox_linear",
    "full_linear",
    "full_rbf",
)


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


def run_single_split_arm(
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
    threshold: float,
    radius: float,
    seed: int,
    rng_stream: np.random.Generator,
) -> dict:
    rep = ReplayArray(len(order))
    iss = np.zeros(len(order), dtype=bool)
    queries = hist_q = revoked = 0
    gate_active = 0.0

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
            a_prior = vlm_prior_from_score(float(scores[a_idx]), threshold, scale=cov.prior_scale)
            cov.add_label(F_mat[a_idx], 1, vlm_prior=a_prior, vlm_positive=True, is_anchor=True)

        hist_interval = max(2, len(order) // max(1, eff_budget // 2))
        for t, idx in enumerate(order):
            sc = float(scores[idx])
            vlm_pos = sc > threshold
            prior = vlm_prior_from_score(sc, threshold, scale=cov.prior_scale)
            pr, prob, _ = cov.propose(F_mat[idx], sc, threshold)
            conf = None
            want_cur = prob >= 0.99 or (pr == 1 and rng_stream.random() < prob)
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
                )
                pr = conf
                revoked += _purify_replay_arm(cov, rep)
            elif queries < eff_budget and (t % hist_interval == 0):
                cand = cov.history_candidate(rep)
                if cand is not None:
                    queries += 1
                    hist_q += 1
                    cov.confirm_history(cand, int(labels[order[cand.index]]))
                    revoked += _purify_replay_arm(cov, rep)
            rep.rewards[t] = pr
            cov.remember(t, F_mat[idx], vlm_pos, conf, vlm_prior=prior)
            iss[t] = bool(pr)

        q_conf = cov.conformal_threshold(alpha=0.05)
        h_pred = np.array(
            [_predict_held_arm(cov, F_mat[i], float(scores[i]), threshold, q_conf=q_conf) for i in held],
            dtype=bool,
        )
        gate_active = 1.0 if cov.is_override_active()[0] else 0.0

    m_iss = clf_metrics(iss, labels[order])
    m_rep = clf_metrics(rep.rewards >= 0.5, labels[order])
    m_hld = clf_metrics(h_pred, labels[held])
    h_prec = float(m_hld["tp"] / max(1, m_hld["tp"] + m_hld["fp"])) if (m_hld["tp"] + m_hld["fp"]) > 0 else 0.0
    h_rec = float(m_hld["tp"] / max(1, m_hld["true_pos"]))
    r_rec = float(m_rep["tp"] / max(1, m_rep["true_pos"]))

    return {
        "queries": float(queries),
        "history_queries": float(hist_q),
        "gate_active_rate": float(gate_active),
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
        "holdout_near_miss_fp": float((h_pred & near_mask[held]).sum()),
    }


def _aggregate_rows(raw_rows: list[dict], arms_order: list[str]) -> tuple[dict, dict]:
    keys = (
        "queries",
        "gate_active_rate",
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
    for r in raw_rows:
        by_task_arm[(r["task"], r["arm"])].append(r)
        by_arm[r["arm"]].append(r)

    per_task: dict[str, dict] = defaultdict(dict)
    tasks = sorted({r["task"] for r in raw_rows})
    for t in tasks:
        for arm in arms_order:
            grp = by_task_arm[(t, arm)]
            per_task[t][arm] = {k: float(np.mean([x[k] for x in grp])) for k in keys}

    agg: dict[str, dict] = {}
    tol = 1e-4
    for arm in arms_order:
        grp = by_arm[arm]
        entry = {k: float(np.mean([x[k] for x in grp])) for k in keys}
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


def run_offline_ablation(rows: list[dict], data: dict[str, np.ndarray], *, mode: str = "strict_no_restore") -> dict:
    labels = np.array([r["reward"] == 5 for r in rows], dtype=bool)
    near_mask = np.array([r["reward"] == 4 for r in rows], dtype=bool)
    scores = data["scores"]
    if mode == "strict_no_restore":
        arm_map = STEPWISE_ARMS
        stress_arms = STRESS_ARMS
    elif mode == "decoupled_restore":
        arm_map = DECOUPLED_ARMS
        stress_arms = DECOUPLED_STRESS_ARMS
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    arm_names = list(arm_map.keys())

    # Part 1: Real RoboRewardBench all-13
    configs = [("qwen_vl", 8), ("qwen_vl", 16), ("dinov2", 16)]
    real_results: dict[str, dict] = {}

    for bb, budget in configs:
        F_mat = data[bb]
        config_rows = []
        for src, (tname, _) in sorted(ALL13_TASKS.items()):
            indices = [i for i, r in enumerate(rows) if r["source"] == src]
            anchors, stream, held = grouped_split(rows, indices)
            threshold = float(np.nextafter(scores[anchors].min(), -np.inf))
            e = F_mat[anchors]
            dmat = np.maximum(0.0, 1.0 - e @ e.T)
            np.fill_diagonal(dmat, np.inf)
            radius = float(np.median(dmat.min(axis=1)) / 2.0)

            for seed in range(19, 29):
                rng_split = np.random.default_rng(seed)
                order = rng_split.permutation(stream)
                eff_budget = min(budget, len(order))
                _ = rng_split.choice(len(order), eff_budget, replace=False)

                for arm in arm_names:
                    m = run_single_split_arm(
                        arm=arm,
                        arm_kw=arm_map[arm],
                        anchors=anchors,
                        order=order,
                        held=held,
                        eff_budget=eff_budget,
                        F_mat=F_mat,
                        scores=scores,
                        labels=labels,
                        near_mask=near_mask,
                        threshold=threshold,
                        radius=radius,
                        seed=seed,
                        rng_stream=deepcopy(rng_split),
                    )
                    m["task"] = tname
                    m["seed"] = seed
                    m["arm"] = arm
                    config_rows.append(m)

        agg, per_task = _aggregate_rows(config_rows, arm_names)
        real_results[f"{bb}_B{budget}"] = {"aggregate": agg, "per_task": per_task}

    # Part 2: Controlled synthetic VLM-strength stress test on real qwen_vl features (B=16)
    F_qwen = data["qwen_vl"]
    task_list = sorted(ALL13_TASKS.items(), key=lambda kv: kv[1][0])
    stress_results: dict[str, dict] = {}
    for target_acc in (0.60, 0.80, 0.90, 0.96):
        s_rows = []
        for t_idx, (src, (tname, _)) in enumerate(task_list):
            indices = [i for i, r in enumerate(rows) if r["source"] == src]
            anchors, stream, held = grouped_split(rows, indices)
            e = F_qwen[anchors]
            dmat = np.maximum(0.0, 1.0 - e @ e.T)
            np.fill_diagonal(dmat, np.inf)
            radius = float(np.median(dmat.min(axis=1)) / 2.0)

            for seed in range(19, 29):
                rng_split = np.random.default_rng(seed)
                order = rng_split.permutation(stream)
                eff_budget = min(16, len(order))
                _ = rng_split.choice(len(order), eff_budget, replace=False)

                rng_syn = np.random.default_rng(seed * 10000 + int(round(target_acc * 100)) * 100 + t_idx)
                syn_scores = np.zeros(len(rows), dtype=np.float64)
                for a_idx in anchors:
                    syn_scores[a_idx] = float(rng_syn.uniform(0.4, 1.6))
                for idx in list(stream) + list(held):
                    flip = rng_syn.random() >= target_acc
                    pred_lbl = (not bool(labels[idx])) if flip else bool(labels[idx])
                    mag = float(rng_syn.uniform(0.4, 1.6))
                    syn_scores[idx] = mag if pred_lbl else -mag

                for arm in stress_arms:
                    m = run_single_split_arm(
                        arm=arm,
                        arm_kw=arm_map[arm],
                        anchors=anchors,
                        order=order,
                        held=held,
                        eff_budget=eff_budget,
                        F_mat=F_qwen,
                        scores=syn_scores,
                        labels=labels,
                        near_mask=near_mask,
                        threshold=0.0,
                        radius=radius,
                        seed=seed,
                        rng_stream=deepcopy(rng_split),
                    )
                    m["task"] = tname
                    m["seed"] = seed
                    m["arm"] = arm
                    s_rows.append(m)

        s_agg, _ = _aggregate_rows(s_rows, list(stress_arms))
        stress_results[f"acc_{int(round(target_acc * 100))}"] = {
            "target_vlm_acc": target_acc,
            "aggregate": {
                arm: {
                    k: s_agg[arm][k]
                    for k in (
                        "holdout_acc",
                        "holdout_f1",
                        "holdout_recall",
                        "holdout_fp",
                        "gate_active_rate",
                        "tasks_acc_below_raw",
                        "worst_task_acc_delta",
                    )
                }
                for arm in stress_arms
            },
        }

    return {
        "mode": mode,
        "total_videos": len(rows),
        "num_tasks": len(ALL13_TASKS),
        "seeds": list(range(19, 29)),
        "arms": arm_names,
        "real_roborewardbench_all13": real_results,
        "synthetic_vlm_strength_stress_qwen_b16": stress_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROBOREWARD_ALL13_CACHE)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "guarded_residual_ablation")
    parser.add_argument("--mode", choices=("strict_no_restore", "decoupled_restore"), default="strict_no_restore")
    args = parser.parse_args()

    rows = prepare_all13(args.cache_dir)
    data = extract_features_all13(args.cache_dir, rows)
    out = run_offline_ablation(rows, data, mode=args.mode)

    args.output.mkdir(parents=True, exist_ok=True)
    out_path = args.output / "summary.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)

    for cfg_name, block in out["real_roborewardbench_all13"].items():
        print(f"\n=== Real RoboRewardBench All-13 ({cfg_name}) ===", flush=True)
        for arm, v in block["aggregate"].items():
            print(
                f"{arm:20s} | q={v['queries']:4.1f} gate={v['gate_active_rate']*100:4.0f}% | "
                f"issFP={v['issued_fp']:4.1f} repFP={v['replay_fp']:4.1f} | "
                f"hAcc={v['holdout_acc']:.3f} hF1={v['holdout_f1']:.3f} hRec={v['holdout_recall']:.3f} "
                f"hFP={v['holdout_fp']:4.1f} hNM={v['holdout_near_miss_fp']:.2f} | "
                f"below(Acc/F1/Rec)={v['tasks_acc_below_raw']}/{v['tasks_f1_below_raw']}/{v['tasks_rec_below_raw']}",
                flush=True,
            )

    print("\n=== Controlled Synthetic VLM-Strength Stress (qwen_vl B=16 on real clips) ===", flush=True)
    for lvl, block in out["synthetic_vlm_strength_stress_qwen_b16"].items():
        print(f"Level {lvl}:", flush=True)
        for arm, v in block["aggregate"].items():
            print(
                f"  {arm:20s} | hAcc={v['holdout_acc']:.3f} hF1={v['holdout_f1']:.3f} hRec={v['holdout_recall']:.3f} "
                f"gate={v['gate_active_rate']*100:4.0f}% belowAcc={v['tasks_acc_below_raw']:2d}/13 "
                f"worstDelta={v['worst_task_acc_delta']:+.3f}",
                flush=True,
            )
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
