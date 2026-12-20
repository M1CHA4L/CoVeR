"""Unified cross-task aggregator for the 5-task x 5-seed visual SAC + CoVeR bidirectional audit benchmark.

Strict mode requires paired runs under multitask_visual_audit/{task}.
Use --allow-legacy-merge for the historical mixed-revision pick_cube runs.
The script checks the shared settings and observed prefix of each fork
and writes:
  - results/multitask_visual_audit/summary.json
  - results/multitask_visual_audit/README.md
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cover.paths import RESULTS_DIR
from experiments.visual_audit.run_bidirectional_online import _pool_cls, load_probe_verifier


def _cls_metrics(truths: Sequence[int], preds: Sequence[int]) -> dict[str, Any]:
    tp = sum(1 for t, p in zip(truths, preds, strict=True) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(truths, preds, strict=True) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(truths, preds, strict=True) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(truths, preds, strict=True) if t == 0 and p == 0)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else None,
        "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else None,
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else None,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None,
    }

TASKS: tuple[str, ...] = ("pick_cube", "usb_insertion", "place_in_bin", "stack_cube", "push_cube")
ARMS: tuple[str, ...] = ("raw_vlm", "cover_orig", "error_risk_rank", "error_risk_gated")
SEEDS: tuple[int, ...] = (251, 257, 263, 269, 271)


def _probe_metrics_from_npz(npz_path: Path, arm: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Compute exact pooled autonomous probe Recall/FPR and final probe success from saved .npz."""
    data = np.load(npz_path, allow_pickle=False)
    steps = [int(s) for s in data["steps"]]
    feats = np.asarray(data["features"], dtype=np.float32)
    scores = np.asarray(data["scores"], dtype=np.float64)
    truths = np.asarray(data["truths"], dtype=np.int64)
    cutoff = float(data["cutoff"])

    all_truths: list[int] = []
    all_ver: list[int] = []
    all_raw: list[int] = []
    for i, step in enumerate(steps):
        t_row = truths[i].tolist()
        r_row = (scores[i] > cutoff).astype(np.int64).tolist()
        if arm == "raw_vlm":
            v_row = list(r_row)
        else:
            ver, cut = load_probe_verifier(data, step)
            v_row = [int(ver.predict_online(feats[i, j], float(scores[i, j]), cut)[0]) for j in range(len(t_row))]
        all_truths.extend(t_row)
        all_ver.extend(v_row)
        all_raw.extend(r_row)

    probe_final = {"terminal": int(truths[-1].sum()), "n": int(truths[-1].size)}
    return _cls_metrics(all_truths, all_ver), _cls_metrics(all_truths, all_raw), probe_final


def validate_sources(docs: Sequence[dict[str, Any]]) -> None:
    """Reject mismatched forks, seed IDs, source revisions and training protocols."""
    common = None
    by_task = {}
    seen = set()
    for d in docs:
        p = d["protocol"]
        task, seed = d.get("task"), d.get("seed")
        if not task or p.get("seed") != seed or p.get("task") != task or (task, seed) in seen:
            raise ValueError("Missing, repeated or inconsistent task/seed")
        seen.add((task, seed))
        if not p.get("source_sha256"):
            raise ValueError("Missing source revision")
        spec = {k: v for k, v in p.items() if k != "seed"}
        if by_task.setdefault(task, spec) != spec:
            raise ValueError(f"Mixed source or training protocol for {task}")
        shared = {k: v for k, v in spec.items() if k not in (
            "task", "cutoff", "calibration_sha256", "updates", "arms", "arm_settings"
        )}
        if common is not None and common != shared:
            raise ValueError(f"Inconsistent cross-task protocol at {task} seed {seed}")
        common = shared
        fields = ("ep", "start", "raw", "score", "truth", "interventions")
        reference = None
        for arm in ARMS:
            rows = d["arms"][arm]["log"][:d["prefix"]]
            prefix = [tuple(row[k] for k in fields) for row in rows]
            if len(rows) != d["prefix"] or (reference is not None and prefix != reference):
                raise ValueError(f"Prefix mismatch at {task} seed {seed} arm {arm}")
            reference = prefix


def _load_task_seed_docs(results_root: Path, task: str, seeds: Sequence[int], *,
                         allow_legacy_merge: bool = False) -> list[dict[str, Any]]:
    """Load and parity-verify per-seed documents containing all 4 core arms for one task."""
    docs: list[dict[str, Any]] = []
    t_dir = results_root / "multitask_visual_audit" / task
    if task == "pick_cube" and not any(t_dir.glob("pick_cube_seed*.json")):
        if not allow_legacy_merge:
            raise ValueError("Missing paired pick_cube runs. Use --allow-legacy-merge only for historical analysis.")
        h_dir = results_root / "h_eval_5seeds"
        r_dir = results_root / "ranker_ablation_5seeds"
        g_dir = results_root / "error_risk_gated_5seeds"
        for s in seeds:
            dh = json.loads((h_dir / f"pick_cube_seed{s}.json").read_text(encoding="utf-8"))
            dr = json.loads((r_dir / f"pick_cube_seed{s}.json").read_text(encoding="utf-8"))
            dg = json.loads((g_dir / f"pick_cube_seed{s}.json").read_text(encoding="utf-8"))
            sources = (dh, dr, dg)
            if any((x["task"], x["seed"]) != (task, s) for x in sources):
                raise ValueError("Historical task/seed mismatch")
            for x in sources:
                for key, value in dg["protocol"].items():
                    if key not in ("arms", "source_sha256", "risk_threshold") and x["protocol"].get(key) != value:
                        raise ValueError(f"Historical protocol mismatch on {key}")
            for key in (
                "demo_ids",
                "prefix_audit_episodes",
                "cutoff",
                "eval_seeds",
                "final_seeds",
                "probe_seeds",
                "episodes",
                "prefix",
                "prefix_k",
                "online_budget",
                "probe_starts",
            ):
                if dh[key] != dr[key] or dh[key] != dg[key]:
                    raise ValueError(f"pick_cube seed {s} parity mismatch on {key}")
            if abs(float(dh["radius"]) - float(dr["radius"])) > 1e-9 or abs(float(dh["radius"]) - float(dg["radius"])) > 1e-9:
                raise ValueError(f"pick_cube seed {s} radius mismatch")

            arms_merged: dict[str, Any] = {}
            for arm_name in ("raw_vlm", "cover_orig"):
                a = dict(dh["arms"][arm_name])
                if "probe_all_ver_metrics" not in a or "probe_final_success" not in a:
                    p_ver, p_raw, p_fin = _probe_metrics_from_npz(
                        h_dir / "probes" / f"pick_cube_seed{s}_{arm_name}.npz", arm_name
                    )
                    a["probe_all_ver_metrics"] = p_ver
                    a["probe_all_raw_metrics"] = p_raw
                    a["probe_final_success"] = p_fin
                arms_merged[arm_name] = a
            arms_merged["error_risk_rank"] = dr["arms"]["error_risk_rank"]
            arms_merged["error_risk_gated"] = dg["arms"]["error_risk_gated"]
            docs.append(
                {
                    "task": task,
                    "seed": int(s),
                    "episodes": int(dg["episodes"]),
                    "prefix": int(dg["prefix"]),
                    "prefix_k": int(dg["prefix_k"]),
                    "online_budget": int(dg["online_budget"]),
                    "probe_starts": int(dg["probe_starts"]),
                    "relabel_mode": str(dg["relabel_mode"]),
                    "cutoff": float(dg["cutoff"]),
                    "arms": arms_merged,
                    "protocol": dg["protocol"],
                    "legacy_sources": {a: x["protocol"]["source_sha256"]
                                       for x in sources for a in x["arms"] if a in ARMS},
                }
            )
        validate_sources(docs)
        return docs

    for s in seeds:
        d = json.loads((t_dir / f"{task}_seed{s}.json").read_text(encoding="utf-8"))
        if (d["task"], d["seed"]) != (task, s):
            raise ValueError(f"File/content mismatch for {task} seed {s}")
        for arm_name in ARMS:
            if arm_name not in d["arms"]:
                raise ValueError(f"Missing arm {arm_name} in {task} seed {s}")
        docs.append(d)
    validate_sources(docs)
    return docs


def _summarize_task(task: str, docs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize one task across its seeds and verify strict protocol parity."""
    episodes = str(docs[0]["episodes"])
    by_arm: dict[str, Any] = {}
    for arm in ARMS:
        rows = [d["arms"][arm] for d in docs]
        for d, x in zip(docs, rows, strict=True):
            if (
                d["episodes"] != 100
                or d["prefix"] != 12
                or d["prefix_k"] != 6
                or d["online_budget"] != 8
                or d["probe_starts"] != 24
            ):
                raise ValueError(f"Protocol mismatch on {task} seed {d['seed']}")
            if arm in ("error_risk_rank", "error_risk_gated"):
                for ev in x["query_events"]:
                    if ev.get("intervened") and not x["settings"].get("include_intervened", False):
                        raise ValueError(f"Intervened episode queried in {task} seed {d['seed']} arm {arm}")
                    if ev.get("relabel_mode") != "directional":
                        raise ValueError(f"Unexpected relabel_mode in {task} seed {d['seed']} arm {arm}")

        n_q_list = [int(x["online_queries"]) for x in rows]
        n_q_tot = sum(n_q_list)
        early_q = sum(1 for x in rows for ev in x["query_events"] if int(ev["at_ep"]) <= 52)
        late_q = sum(1 for x in rows for ev in x["query_events"] if int(ev["at_ep"]) > 52)
        early_hit = sum(1 for x in rows for ev in x["query_events"] if int(ev["at_ep"]) <= 52 and ev["was_error_fixed"])
        late_hit = sum(1 for x in rows for ev in x["query_events"] if int(ev["at_ep"]) > 52 and ev["was_error_fixed"])
        n_hit = sum(int(x["query_errors_fixed"]) for x in rows)
        int_q = sum(1 for x in rows for ev in x["query_events"] if ev.get("intervened", False))

        held_term = sum(int(x["held"][episodes]["terminal"]) for x in rows)
        held_n = sum(int(x["held"][episodes]["n"]) for x in rows)
        probe_term = sum(int(x["probe_final_success"]["terminal"]) for x in rows)
        probe_n = sum(int(x["probe_final_success"]["n"]) for x in rows)
        eval5_sum = sum(int(x["eval_last5_sum"]) for x in rows)
        eval5_n = sum(int(x["eval_last5_n"]) for x in rows)
        auto_succ = sum(int(x["autonomous_train_succ"]) for x in rows)
        auto_n = sum(int(x["autonomous_train_n"]) for x in rows)

        all_pairs = [p for x in rows for p in x["progress_faithfulness"]["pairs"]]
        ver_mae = float(100.0 * np.mean([p["ver_ae"] for p in all_pairs])) if all_pairs else None
        raw_mae = float(100.0 * np.mean([p["raw_ae"] for p in all_pairs])) if all_pairs else None
        ver_fp_prog = sum(int(p["ver_false_progress"]) for p in all_pairs)
        ver_fn_prog = sum(int(p["ver_missed_progress"]) for p in all_pairs)

        chan_c = Counter()
        for x in rows:
            chan_c.update(x["query_channels"])

        by_arm[arm] = {
            "n_seeds": len(rows),
            "online_queries_per_seed": n_q_list,
            "online_queries_total": n_q_tot,
            "early_queries": early_q,
            "late_queries": late_q,
            "early_hits": early_hit,
            "late_hits": late_hit,
            "query_errors_fixed_total": n_hit,
            "query_hit_rate": float(n_hit / n_q_tot) if n_q_tot > 0 else None,
            "late_hit_rate": float(late_hit / late_q) if late_q > 0 else None,
            "intervened_queries": int_q,
            "query_channels": dict(chan_c),
            "held_final_term": held_term,
            "held_final_n": held_n,
            "held_final_rate": float(held_term / held_n) if held_n > 0 else None,
            "held_per_seed": [int(x["held"][episodes]["terminal"]) for x in rows],
            "probe_final_term": probe_term,
            "probe_final_n": probe_n,
            "probe_final_rate": float(probe_term / probe_n) if probe_n > 0 else None,
            "probe_per_seed": [int(x["probe_final_success"]["terminal"]) for x in rows],
            "eval_last5_sum": eval5_sum,
            "eval_last5_n": eval5_n,
            "eval_last5_rate": float(eval5_sum / eval5_n) if eval5_n > 0 else None,
            "autonomous_train_succ": auto_succ,
            "autonomous_train_n": auto_n,
            "online_auto": _pool_cls([x["online_auto_metrics"] for x in rows]),
            "final_replay_all": _pool_cls([x["final_replay_all_metrics"] for x in rows]),
            "probe_all_ver": _pool_cls([x["probe_all_ver_metrics"] for x in rows]),
            "probe_all_raw": _pool_cls([x["probe_all_raw_metrics"] for x in rows]),
            "retro_totals": {
                k: sum(int(x["retro_totals"][k]) for x in rows)
                for k in ("revoked_fp", "revoked_tp", "restored_tp", "restored_fp")
            },
            "progress_faithfulness": {
                "n_pairs": len(all_pairs),
                "ver_mae_pp": ver_mae,
                "raw_mae_pp": raw_mae,
                "ver_false_progress": ver_fp_prog,
                "ver_missed_progress": ver_fn_prog,
            },
        }
    return {
        "task": task,
        "seeds": [int(d["seed"]) for d in docs],
        "cutoffs": [float(d["cutoff"]) for d in docs],
        "sources": [d.get("legacy_sources", {a: d["protocol"]["source_sha256"] for a in ARMS}) for d in docs],
        "cutoff": float(docs[0]["cutoff"]) if docs[0]["protocol"].get("cutoff_source") != "demo_anchors" else None,
        "by_arm": by_arm,
    }


def _aggregate_overall(per_task: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate pooled and macro-averaged metrics across all tasks."""
    tasks = list(per_task.keys())
    overall: dict[str, Any] = {}
    for arm in ARMS:
        t_rows = [per_task[t]["by_arm"][arm] for t in tasks]
        n_q = sum(r["online_queries_total"] for r in t_rows)
        e_q = sum(r["early_queries"] for r in t_rows)
        l_q = sum(r["late_queries"] for r in t_rows)
        n_hit = sum(r["query_errors_fixed_total"] for r in t_rows)
        l_hit = sum(r["late_hits"] for r in t_rows)
        int_q = sum(r["intervened_queries"] for r in t_rows)

        held_t = sum(r["held_final_term"] for r in t_rows)
        held_n = sum(r["held_final_n"] for r in t_rows)
        probe_t = sum(r["probe_final_term"] for r in t_rows)
        probe_n = sum(r["probe_final_n"] for r in t_rows)
        ev5_t = sum(r["eval_last5_sum"] for r in t_rows)
        ev5_n = sum(r["eval_last5_n"] for r in t_rows)
        auto_t = sum(r["autonomous_train_succ"] for r in t_rows)
        auto_n = sum(r["autonomous_train_n"] for r in t_rows)

        p_ver = _pool_cls([r["probe_all_ver"] for r in t_rows])
        p_raw = _pool_cls([r["probe_all_raw"] for r in t_rows])
        rep = _pool_cls([r["final_replay_all"] for r in t_rows])
        on_auto = _pool_cls([r["online_auto"] for r in t_rows])

        retro = {
            k: sum(r["retro_totals"][k] for r in t_rows)
            for k in ("revoked_fp", "revoked_tp", "restored_tp", "restored_fp")
        }
        maes = [r["progress_faithfulness"]["ver_mae_pp"] for r in t_rows if r["progress_faithfulness"]["ver_mae_pp"] is not None]
        raw_maes = [r["progress_faithfulness"]["raw_mae_pp"] for r in t_rows if r["progress_faithfulness"]["raw_mae_pp"] is not None]
        fp_prog = sum(r["progress_faithfulness"]["ver_false_progress"] for r in t_rows)
        fn_prog = sum(r["progress_faithfulness"]["ver_missed_progress"] for r in t_rows)
        n_pairs = sum(r["progress_faithfulness"]["n_pairs"] for r in t_rows)

        overall[arm] = {
            "online_queries_total": n_q,
            "online_queries_mean_per_run": float(n_q / (len(tasks) * len(SEEDS))),
            "early_queries": e_q,
            "late_queries": l_q,
            "query_errors_fixed_total": n_hit,
            "query_hit_rate": float(n_hit / n_q) if n_q > 0 else None,
            "late_hits": l_hit,
            "late_hit_rate": float(l_hit / l_q) if l_q > 0 else None,
            "intervened_queries": int_q,
            "held_final_term": held_t,
            "held_final_n": held_n,
            "held_final_rate": float(held_t / held_n) if held_n > 0 else None,
            "probe_final_term": probe_t,
            "probe_final_n": probe_n,
            "probe_final_rate": float(probe_t / probe_n) if probe_n > 0 else None,
            "eval_last5_sum": ev5_t,
            "eval_last5_n": ev5_n,
            "eval_last5_rate": float(ev5_t / ev5_n) if ev5_n > 0 else None,
            "autonomous_train_succ": auto_t,
            "autonomous_train_n": auto_n,
            "online_auto": on_auto,
            "final_replay_all": rep,
            "probe_all_ver": p_ver,
            "probe_all_raw": p_raw,
            "retro_totals": retro,
            "ver_mae_pp_mean": float(np.mean(maes)) if maes else None,
            "raw_mae_pp_mean": float(np.mean(raw_maes)) if raw_maes else None,
            "ver_false_progress": fp_prog,
            "ver_missed_progress": fn_prog,
            "n_pairs": n_pairs,
        }
    return overall


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def _fmt(val: float | None) -> str:
    return "—" if val is None else f"{val:.2f}"


def write_master_readme(out_dir: Path, payload: dict[str, Any]) -> None:
    tasks = payload["tasks"]
    seeds = payload["seeds"]
    overall = payload["overall"]
    per_task = payload["per_task"]

    lines = [
        "# 5 任务 × 5 种子双相机视觉 SAC + CoVeR 双向主动核验总报告",
        "",
        f"- **任务集合（5 场景）**：`{tasks}`（覆盖 4-DoF 抓取、3-DoF 精密插孔、4-DoF 放置入箱、4-DoF 多物体叠放、3-DoF 推方块）。",
        ("- 抓取任务合并了历史代码版本，仅作描述性比较。" if payload["legacy_merge"] else "- 已核对各任务的配对前缀和代码版本。"),
        "- 双相机 128×128 RGB + 本体感知 RLPD SAC（无 BC 预热，二值 0/1 奖励，前 49 轮中有 19 轮脚本接管）。"
        f"种子 `{seeds}`（共 `25` 次独立训练/方法，`100` 次完整训练运行），`100` 回合（共享前缀 `12` 轮 + 前缀无偏核验 `6` 次 + 在线核验上限 `8` 次，风险门控组使用阈值 {payload['risk_threshold']} 和冷却 {payload['min_gap']}，只有双向组执行在线方向性重标，独立探针 `24` 起点 × `7` 检查点 = `4,200` 条自主探针轨迹/方法）。",
        "",
        "## 一、5 任务总览（池化统计，每方法 25 次运行 · 4,200 条自主探针）",
        "",
        "| 方法 | 在线询问总数 (早/晚) | 接管回合核验 | 纠错命中 (后半段 ep>52) | 回溯撤销(FP/TP) · 恢复(TP/FP) | 终态回放 FP / FN | 全探针自主 Recall / FPR | 进步追踪 MAE / 假进步 | 最终留出 (300) | 最终探针 (600) | 末5次评估 (1125) | 后50轮自主成功 (1250) |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        o = overall[arm]
        q_str = f"{o['online_queries_total']} ({o['early_queries']}/{o['late_queries']})"
        hit_str = (
            f"{o['query_errors_fixed_total']}/{o['online_queries_total']} ({_pct(o['query_hit_rate'])}) · `{o['late_hits']}/{o['late_queries']}`"
            if o["online_queries_total"]
            else "0/0 (—)"
        )
        rt = o["retro_totals"]
        retro_str = f"{rt['revoked_fp']}FP/{rt['revoked_tp']}TP · {rt['restored_tp']}TP/{rt['restored_fp']}FP"
        rep = o["final_replay_all"]
        pv = o["probe_all_ver"]
        lines.append(
            f"| `{arm}` | {q_str} | {o['intervened_queries']} | {hit_str} | {retro_str} | "
            f"{rep['fp']} / {rep['fn']} | {_pct(pv['recall'])} / {_pct(pv['fpr'])} ({pv['tp']}/{pv['tp']+pv['fn']}) | "
            f"{_fmt(o['ver_mae_pp_mean'])} pp · {o['ver_false_progress']}/{o['n_pairs']} | "
            f"{o['held_final_term']}/{o['held_final_n']} ({_pct(o['held_final_rate'])}) | "
            f"{o['probe_final_term']}/{o['probe_final_n']} ({_pct(o['probe_final_rate'])}) | "
            f"{o['eval_last5_sum']}/{o['eval_last5_n']} ({_pct(o['eval_last5_rate'])}) | "
            f"{o['autonomous_train_succ']}/{o['autonomous_train_n']} |"
        )

    lines.extend(["", "## 二、分任务详细对比（每任务 5 种子 · 840 条自主探针/方法）", ""])
    for task in tasks:
        td = per_task[task]
        lines.extend(
            [
                f"### `{task}`（逐种子阈值 `{td['cutoffs']}`）",
                "",
                "| 方法 | 在线核验 (逐种子) | 纠错命中 | 回溯撤销 / 恢复 | 终态回放 FP/FN | 全探针自主 Recall / FPR | 进步 MAE / 假进步 | 最终留出 (60) | 最终探针 (120) | 末5次评估 (225) |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in ARMS:
            a = td["by_arm"][arm]
            qs = "/".join(str(v) for v in a["online_queries_per_seed"])
            hit = f"{a['query_errors_fixed_total']}/{a['online_queries_total']} ({_pct(a['query_hit_rate'])})" if a["online_queries_total"] else "—"
            rt = a["retro_totals"]
            retro = f"{rt['revoked_fp']}FP/{rt['revoked_tp']}TP · {rt['restored_tp']}TP/{rt['restored_fp']}FP"
            rep = a["final_replay_all"]
            pv = a["probe_all_ver"]
            pf = a["progress_faithfulness"]
            lines.append(
                f"| `{arm}` | {a['online_queries_total']} (`{qs}`) | {hit} | {retro} | "
                f"{rep['fp']} / {rep['fn']} | {_pct(pv['recall'])} / {_pct(pv['fpr'])} | "
                f"{_fmt(pf['ver_mae_pp'])} pp · {pf['ver_false_progress']}/{pf['n_pairs']} | "
                f"{a['held_final_term']}/{a['held_final_n']} ({_pct(a['held_final_rate'])}) | "
                f"{a['probe_final_term']}/{a['probe_final_n']} ({_pct(a['probe_final_rate'])}) | "
                f"{a['eval_last5_sum']}/{a['eval_last5_n']} ({_pct(a['eval_last5_rate'])}) |"
            )
        lines.append("")

    (out_dir / "README.md").write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "multitask_visual_audit")
    parser.add_argument("--allow-legacy-merge", action="store_true")
    parser.add_argument("--no-readme", action="store_true")
    args = parser.parse_args()

    per_task: dict[str, Any] = {}
    all_docs = []
    for task in TASKS:
        docs = _load_task_seed_docs(args.results_root, task, SEEDS, allow_legacy_merge=args.allow_legacy_merge)
        all_docs.extend(docs)
        per_task[task] = _summarize_task(task, docs)

    validate_sources(all_docs)
    overall = _aggregate_overall(per_task)
    payload = {
        "legacy_merge": any("legacy_sources" in d for d in all_docs),
        "risk_threshold": all_docs[0]["protocol"]["risk_threshold"],
        "min_gap": all_docs[0]["protocol"]["min_gap"],
        "tasks": list(TASKS),
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "overall": overall,
        "per_task": per_task,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not args.no_readme:
        write_master_readme(args.out, payload)
    print(f"Saved 5-task master summary to {args.out}", flush=True)


if __name__ == "__main__":
    main()
