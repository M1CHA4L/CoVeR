"""Paired statistical aggregator for the 6-group (A-F) dual-camera visual SAC SARA history ablation.

Loads strictly paired runs from:
  results/sara_history_sac_ablation/{task}/{task}_seed{seed}.json

Validates protocol & invariant parity, computes all 5 core metrics (training AUC,
final success rate, interaction steps to threshold, historical wrong-reward repeated
sampling counts, and extra compute cost), runs exact paired sign-flip tests and
10,000-draw bootstrap CIs, and writes:
  - results/sara_history_sac_ablation/summary.json
  - results/sara_history_sac_ablation/README.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.visual_audit import run_sara_history_sac_ablation as runner

DEFAULT_TASKS: tuple[str, ...] = ("place_in_bin", "pick_cube", "usb_insertion", "push_cube")
DEFAULT_SEEDS: tuple[int, ...] = (251, 257, 263, 269, 271)
ARMS: tuple[str, ...] = runner.ARMS
ARM_META: dict[str, tuple[str, str, str]] = {
    "A_oracle": ("A", "Oracle 真值", "全程正确"),
    "B_sara_future": ("B", "SARA Risk", "只修未来"),
    "C_sara_oracle_hist": ("C", "SARA Risk", "Oracle 修正历史"),
    "D_sara_relabel": ("D", "SARA Risk", "局部头自动重标"),
    "E_sara_priority": ("E", "SARA Risk", "自动重标 + 优先回放"),
    "F_sara_td_weight": ("F", "SARA Risk", "自动重标 + TD 加权"),
}
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("A_oracle", "B_sara_future", "参考上限 vs 基线（Oracle − SARA 只修未来）"),
    ("C_sara_oracle_hist", "B_sara_future", "历史错奖真实损失（Oracle 修正历史 − 只修未来）"),
    ("D_sara_relabel", "B_sara_future", "可部署局部头自动重标增益（自动重标 − 只修未来）"),
    ("C_sara_oracle_hist", "D_sara_relabel", "自动重标相对 Oracle 历史修正的剩余差距（C − D）"),
    ("E_sara_priority", "D_sara_relabel", "优先回放边际效应（自动重标+优先回放 − 自动重标）"),
    ("F_sara_td_weight", "D_sara_relabel", "奖励可信度 TD 加权边际效应（自动重标+TD加权 − 自动重标）"),
)


def exact_sign_flip_pvalue(diffs: Sequence[float]) -> float:
    """Exact two-sided paired sign-flip permutation p-value over all 2^n assignments (chunked)."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return 1.0
    obs = abs(float(arr.mean()))
    if obs <= 1e-12:
        return 1.0
    if n > 20:
        rng = np.random.default_rng(2026)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(200000, n))
        means = np.abs((signs @ arr) / float(n))
        return float((np.sum(means >= obs - 1e-12) + 1) / (means.size + 1))

    total = 1 << n
    bit_positions = np.arange(n, dtype=np.uint32)
    chunk_size = min(total, 65536)
    ge_count = 0
    for start in range(0, total, chunk_size):
        end = min(total, start + chunk_size)
        idx = np.arange(start, end, dtype=np.uint32)[:, None]
        signs = 2.0 * (((idx >> bit_positions) & 1).astype(np.float64)) - 1.0
        means = np.abs((signs @ arr) / float(n))
        ge_count += int(np.sum(means >= obs - 1e-12))
    return float(ge_count / total)


def bootstrap_ci(diffs: Sequence[float], *, n_boot: int = 10000, seed: int = 2026) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def _mean_or_none(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return None if not clean else float(np.mean(clean))


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def _fmt(val: float | None, digits: int = 1) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _aggregate_arm(docs: Sequence[dict[str, Any]], arm: str) -> dict[str, Any]:
    rows = [d["arms"][arm] for d in docs]
    oracle_rows = [d["arms"]["A_oracle"] for d in docs]
    future_rows = [d["arms"]["B_sara_future"] for d in docs]
    n = len(rows)

    last5_sum = sum(int(r["eval_last5_sum"]) for r in rows)
    last5_n = sum(int(r["eval_last5_n"]) for r in rows)
    held_sum = sum(int(r["held_final"]["terminal"]) for r in rows)
    held_n = sum(int(r["held_final"]["n"]) for r in rows)
    probe_sum = sum(int(r["probe_final"]["terminal"]) for r in rows)
    probe_n = sum(int(r["probe_final"]["n"]) for r in rows)
    f36_sum = sum(int(r["final_36_sum"]) for r in rows)
    f36_n = sum(int(r["final_36_n"]) for r in rows)
    late_sum = sum(int(r["late_auto_sum"]) for r in rows)
    late_n = sum(int(r["late_auto_n"]) for r in rows)

    s50_reached = [r["steps_to_50pct"]["steps_raw"] for r in rows if r["steps_to_50pct"]["reached"]]
    s33_reached = [r["steps_to_33pct"]["steps_raw"] for r in rows if r["steps_to_33pct"]["reached"]]
    s50_sus_reached = [
        r["steps_to_50pct_sustained2"]["steps_raw"] for r in rows if r["steps_to_50pct_sustained2"]["reached"]
    ]

    extra_vs_a = [
        float(r["timings"]["train_total_s"] - o["timings"]["train_total_s"])
        for r, o in zip(rows, oracle_rows, strict=True)
    ]
    extra_vs_b_ms_ep = [
        float(r["timings"]["train_total_ms_per_ep"] - f["timings"]["train_total_ms_per_ep"])
        for r, f in zip(rows, future_rows, strict=True)
    ]
    method_minus_vlm_ms = [
        float(
            r["timings"]["head_audit_relabel_ms_per_ep"]
            + r["timings"]["priority_queue_ms_per_ep"]
            + r["timings"]["td_weight_ms_per_ep"]
        )
        for r in rows
    ]

    return {
        "n_runs": n,
        "train_auc_mean": float(np.mean([float(r["train_auc"]) for r in rows])),
        "curve_mean_online": float(np.mean([float(r["curve_mean_online"]) for r in rows])),
        "eval_last5_sum": last5_sum,
        "eval_last5_n": last5_n,
        "eval_last5_rate": float(last5_sum / max(1, last5_n)),
        "held_final_sum": held_sum,
        "held_final_n": held_n,
        "held_final_rate": float(held_sum / max(1, held_n)),
        "probe_final_sum": probe_sum,
        "probe_final_n": probe_n,
        "probe_final_rate": float(probe_sum / max(1, probe_n)),
        "final_36_sum": f36_sum,
        "final_36_n": f36_n,
        "final_36_rate": float(f36_sum / max(1, f36_n)),
        "late_auto_sum": late_sum,
        "late_auto_n": late_n,
        "late_auto_rate": float(late_sum / max(1, late_n)),
        "steps_to_50pct_hit_count": len(s50_reached),
        "steps_to_50pct_hit_rate": float(len(s50_reached) / max(1, n)),
        "steps_to_50pct_censored_mean": float(np.mean([r["steps_to_50pct"]["steps_censored"] for r in rows])),
        "steps_to_50pct_hits_mean": _mean_or_none(s50_reached),
        "steps_to_50pct_sus2_hit_count": len(s50_sus_reached),
        "steps_to_50pct_sus2_censored_mean": float(
            np.mean([r["steps_to_50pct_sustained2"]["steps_censored"] for r in rows])
        ),
        "steps_to_33pct_hit_count": len(s33_reached),
        "steps_to_33pct_hit_rate": float(len(s33_reached) / max(1, n)),
        "steps_to_33pct_censored_mean": float(np.mean([r["steps_to_33pct"]["steps_censored"] for r in rows])),
        "steps_to_33pct_hits_mean": _mean_or_none(s33_reached),
        "online_queries_total": sum(int(r["online_queries"]) for r in rows),
        "online_queries_mean": float(np.mean([int(r["online_queries"]) for r in rows])),
        "query_errors_fixed_total": sum(int(r["query_errors_fixed"]) for r in rows),
        "final_replay_fp_total": sum(int(r["final_replay_all"]["fp"]) for r in rows),
        "final_replay_fn_total": sum(int(r["final_replay_all"]["fn"]) for r in rows),
        "final_replay_fp_mean": float(np.mean([int(r["final_replay_all"]["fp"]) for r in rows])),
        "final_replay_fn_mean": float(np.mean([int(r["final_replay_all"]["fn"]) for r in rows])),
        "hist_fp_traj_mean": float(np.mean([int(r["exposure_total"]["hist_fp_traj_samples"]) for r in rows])),
        "hist_fp_term_mean": float(np.mean([int(r["exposure_total"]["hist_fp_terminal_samples"]) for r in rows])),
        "hist_fn_traj_mean": float(np.mean([int(r["exposure_total"]["hist_fn_traj_samples"]) for r in rows])),
        "hist_fn_term_mean": float(np.mean([int(r["exposure_total"]["hist_fn_terminal_samples"]) for r in rows])),
        "hist_wrong_traj_mean": float(np.mean([int(r["exposure_total"]["hist_wrong_traj_samples"]) for r in rows])),
        "hist_wrong_term_mean": float(
            np.mean([int(r["exposure_total"]["hist_wrong_terminal_samples"]) for r in rows])
        ),
        "post_fork_hist_fp_traj_mean": float(
            np.mean([int(r["exposure_post_fork"]["hist_fp_traj_samples"]) for r in rows])
        ),
        "post_fork_hist_fn_traj_mean": float(
            np.mean([int(r["exposure_post_fork"]["hist_fn_traj_samples"]) for r in rows])
        ),
        "priority_injected_mean": float(np.mean([int(r["exposure_total"]["priority_injected_samples"]) for r in rows])),
        "td_weight_fp_mean": _mean_or_none([r["exposure_post_fork"]["td_weight_fp_mean"] for r in rows]),
        "td_weight_tp_mean": _mean_or_none([r["exposure_post_fork"]["td_weight_tp_mean"] for r in rows]),
        "train_total_s_mean": float(np.mean([float(r["timings"]["train_total_s"]) for r in rows])),
        "vlm_score_s_mean": float(np.mean([float(r["timings"]["vlm_score_s"]) for r in rows])),
        "sac_update_s_mean": float(np.mean([float(r["timings"]["sac_update_s"]) for r in rows])),
        "head_audit_ms_ep_mean": float(np.mean([float(r["timings"]["head_audit_relabel_ms_per_ep"]) for r in rows])),
        "priority_queue_ms_ep_mean": float(np.mean([float(r["timings"]["priority_queue_ms_per_ep"]) for r in rows])),
        "td_weight_ms_ep_mean": float(np.mean([float(r["timings"]["td_weight_ms_per_ep"]) for r in rows])),
        "non_vlm_overhead_ms_ep_mean": float(np.mean(method_minus_vlm_ms)),
        "extra_vs_oracle_s_mean": float(np.mean(extra_vs_a)),
        "extra_vs_future_ms_ep_mean": float(np.mean(extra_vs_b_ms_ep)),
    }


def _paired_contrast(
    docs: Sequence[dict[str, Any]],
    left: str,
    right: str,
    tasks: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    metrics = [
        ("train_auc_pp", "训练 AUC (pp)", lambda r: 100.0 * float(r["train_auc"])),
        ("eval_last5_pp", "末 5 轮评估 (pp)", lambda r: 100.0 * float(r["eval_last5_rate"])),
        ("final_36_pp", "最终 36 起点 (pp)", lambda r: 100.0 * float(r["final_36_rate"])),
        ("held_12_pp", "最终留出 12 起点 (pp)", lambda r: 100.0 * float(r["held_final"]["rate"])),
        ("probe_24_pp", "最终探针 24 起点 (pp)", lambda r: 100.0 * float(r["probe_final"]["rate"])),
        ("steps_to_50pct", "达 50% 步数 (截断)", lambda r: float(r["steps_to_50pct"]["steps_censored"])),
        ("steps_to_33pct", "达 33% 步数 (截断)", lambda r: float(r["steps_to_33pct"]["steps_censored"])),
        ("hist_fp_traj", "历史 FP 轨迹采样 (次)", lambda r: float(r["exposure_total"]["hist_fp_traj_samples"])),
        ("hist_wrong_traj", "历史总错奖采样 (次)", lambda r: float(r["exposure_total"]["hist_wrong_traj_samples"])),
        ("train_total_s", "训练总耗时 (s)", lambda r: float(r["timings"]["train_total_s"])),
    ]
    out: dict[str, Any] = {}
    for key, label, fn in metrics:
        diffs = [fn(d["arms"][left]) - fn(d["arms"][right]) for d in docs]
        ci_lo, ci_hi = bootstrap_ci(diffs)
        by_task = {}
        for t in tasks:
            td = [fn(d["arms"][left]) - fn(d["arms"][right]) for d in docs if d["task"] == t]
            by_task[t] = float(np.mean(td)) if td else None
        seed_means = []
        for s in seeds:
            sd = [fn(d["arms"][left]) - fn(d["arms"][right]) for d in docs if int(d["seed"]) == int(s)]
            if sd:
                seed_means.append(float(np.mean(sd)))
        wins = sum(1 for x in diffs if x > 1e-12)
        ties = sum(1 for x in diffs if abs(x) <= 1e-12)
        losses = sum(1 for x in diffs if x < -1e-12)
        out[key] = {
            "label": label,
            "mean_diff": float(np.mean(diffs)),
            "ci95": [ci_lo, ci_hi],
            "wtl": [wins, ties, losses],
            "by_task": by_task,
            "p_pairs": exact_sign_flip_pvalue(diffs),
            "p_seeds": exact_sign_flip_pvalue(seed_means) if seed_means else 1.0,
        }
    return out


def _render_arm_table(agg_map: dict[str, dict[str, Any]]) -> list[str]:
    lines = [
        "| 组 | 奖励 / 历史修正 | 训练 AUC | 末 5 轮 | 最终 36 起点 (`留出12 / 探针24`) | 达 50% 步数 (达标数, 命中均值) | 达 33% 步数 (达标数) | 历史错奖采样 `FP / FN` (末步FP) | 终态回放 `FP/FN` | 训练耗时 (`VLM` / `头+重标+队列+TD`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        a = agg_map[arm]
        code, src, hist = ARM_META[arm]
        n = a["n_runs"]
        s50_hit = "—" if a["steps_to_50pct_hits_mean"] is None else f"{a['steps_to_50pct_hits_mean']:.0f}"
        lines.append(
            f"| **{code}** | {src} · {hist} | **{_pct(a['train_auc_mean'])}** | {_pct(a['eval_last5_rate'])} "
            f"| **{_pct(a['final_36_rate'])}** ({_pct(a['held_final_rate'])} / {_pct(a['probe_final_rate'])}) "
            f"| {a['steps_to_50pct_censored_mean']:.0f} ({a['steps_to_50pct_hit_count']}/{n}, {s50_hit}) "
            f"| {a['steps_to_33pct_censored_mean']:.0f} ({a['steps_to_33pct_hit_count']}/{n}) "
            f"| {a['hist_fp_traj_mean']:.0f} / {a['hist_fn_traj_mean']:.0f} ({a['hist_fp_term_mean']:.0f}) "
            f"| {a['final_replay_fp_total']}/{a['final_replay_fn_total']} "
            f"| {a['train_total_s_mean']:.1f}s ({a['vlm_score_s_mean']:.1f}s / {a['non_vlm_overhead_ms_ep_mean']:.2f} ms/ep) |"
        )
    return lines


def summarize(root: Path, tasks: Sequence[str], seeds: Sequence[int]) -> dict[str, Any]:
    docs: list[dict[str, Any]] = []
    for t in tasks:
        for s in seeds:
            p = root / t / f"{t}_seed{s}.json"
            if not p.is_file():
                raise FileNotFoundError(f"Missing required result file: {p}")
            doc = json.loads(p.read_text(encoding="utf-8"))
            proto = doc["protocol"]
            runner._verify_seed_invariants(
                doc,
                episodes=int(proto["episodes"]),
                prefix=int(proto["prefix"]),
                anchor_count=int(proto["anchor_count"]),
                prefix_k=int(proto["prefix_k"]),
            )
            docs.append(doc)

    # Runs before the action/reward split excluded assisted candidates and protected positives.
    eligibility = {d["protocol"].get("include_intervened", False) for d in docs}
    if len(eligibility) != 1:
        raise ValueError("Mixed intervention audit protocols. Summarize each protocol separately.")
    include_intervened = eligibility.pop()
    overall = {arm: _aggregate_arm(docs, arm) for arm in ARMS}
    by_task = {
        t: {arm: _aggregate_arm([d for d in docs if d["task"] == t], arm) for arm in ARMS}
        for t in tasks
    }
    trainable_tasks = [t for t in tasks if by_task[t]["A_oracle"]["final_36_rate"] >= 0.25]
    bottlenecked_tasks = [t for t in tasks if t not in trainable_tasks]
    trainable_docs = [d for d in docs if d["task"] in trainable_tasks]
    trainable_agg = {arm: _aggregate_arm(trainable_docs, arm) for arm in ARMS} if trainable_docs else {}

    contrasts_all = {
        f"{l}_minus_{r}": {
            "title": title,
            "left": l,
            "right": r,
            "metrics": _paired_contrast(docs, l, r, tasks, seeds),
        }
        for l, r, title in CONTRASTS
    }
    contrasts_trainable = (
        {
            f"{l}_minus_{r}": {
                "title": title,
                "left": l,
                "right": r,
                "metrics": _paired_contrast(trainable_docs, l, r, trainable_tasks, seeds),
            }
            for l, r, title in CONTRASTS
        }
        if trainable_docs
        else {}
    )

    summary = {
        "tasks": list(tasks),
        "seeds": [int(s) for s in seeds],
        "arms": list(ARMS),
        "n_pairs": len(docs),
        "include_intervened": include_intervened,
        "trainable_tasks_oracle_ge_25pct": trainable_tasks,
        "bottlenecked_tasks_oracle_lt_25pct": bottlenecked_tasks,
        "overall": overall,
        "trainable_subset": trainable_agg,
        "by_task": by_task,
        "contrasts_all": contrasts_all,
        "contrasts_trainable": contrasts_trainable,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Render concise, honest Chinese Markdown report
    lines: list[str] = [
        f"# 双相机无 BC 视觉 SAC 六组（A–F）历史修正与奖励可信度严格配对消融报告",
        "",
        f"- **实验网格**：`{list(tasks)}` × 种子 `{list(seeds)}` = **{len(docs)} 组配对 / {len(docs) * len(ARMS)} 次 100 回合双相机视觉 SAC 运行**。",
        f"- **严格不变量**：所有 6 组共享相同的双相机 ResNet10 RLPD SAC 结构、**零 BC**（`bc_steps=0, critic_steps=0, bc_weight=0.0, ood_weight=0.0`）、`demo_count=10`（`demo_pct=50`）、脚本接管计划 `v.assisted(ep)`（前 49 轮 19 次接管，后 51 轮 0 接管）、每轮更新次数 `TASK_SPECS[task]['updates']`；B–F 共享第 1–12 轮原始 VLM 前缀、5 示范锚点阈值（0 额外校准轨迹）与第 12 轮局部修正头（`DualSpeedCoVeR.make_localized`），在线统一使用 `SARA Risk`（`error_risk_gated`, 预算 8, `risk_threshold=0.35`, `min_gap=5`）。",
        "",
        ("接管与自主回合采用相同的核验及重标规则。" if include_intervened else
         "旧版协议排除了接管回合的在线核验，并保护其未经确认的正奖。"),
        "",
        "## 1. 全任务总表（全部配对汇总）",
        "",
        *_render_arm_table(overall),
        "",
    ]

    if trainable_tasks and bottlenecked_tasks:
        lines.extend(
            [
                f"## 2. 按 Oracle 视觉 SAC 可学性分层（判定标准：`A_oracle` 最终 36 起点 ≥ 25%）",
                "",
                f"- **Oracle 可稳定训练任务**：`{trainable_tasks}`（{len(trainable_docs)} 对 / {len(trainable_docs)*len(ARMS)} 次运行）",
                f"- **Oracle 自身受视觉 RL 探索/时长限制任务**：`{bottlenecked_tasks}`",
                "",
                *_render_arm_table(trainable_agg),
                "",
            ]
        )

    lines.extend(["## 3. 分任务明细（每任务 5 种子，每组 180 独立终态起点）", ""])
    for t in tasks:
        h = int(next(d["horizon"] for d in docs if d["task"] == t))
        lines.extend([f"### `{t}`（`horizon={h}`, 总交互步数 `{100 * h}`）", "", *_render_arm_table(by_task[t]), ""])

    lines.extend([f"## 4. 严格配对统计检验（精确符号翻转 `p({len(docs)}对)` + 5 独立种子均值 `p(5种子)` + 10,000 次 Bootstrap 95% CI）", ""])
    for key, c in contrasts_all.items():
        lines.extend(
            [
                f"### {c['title']} (`{c['left']}` − `{c['right']}`)",
                "",
                "| 指标 | 配对均值差 | 95% Bootstrap CI | 胜/平/负 | 分任务均值差 | `p(全部配对)` | `p(5种子)` |",
                "|---|---:|---:|---:|---|---:|---:|",
            ]
        )
        for mkey in (
            "train_auc_pp",
            "eval_last5_pp",
            "final_36_pp",
            "steps_to_50pct",
            "steps_to_33pct",
            "hist_fp_traj",
            "hist_wrong_traj",
            "train_total_s",
        ):
            m = c["metrics"][mkey]
            lo, hi = m["ci95"]
            wtl = f"{m['wtl'][0]}/{m['wtl'][1]}/{m['wtl'][2]}"
            bt = " / ".join(f"{t[:4]}:{m['by_task'][t]:+.1f}" for t in tasks if m["by_task"][t] is not None)
            lines.append(
                f"| {m['label']} | **{m['mean_diff']:+.2f}** | [{lo:+.2f}, {hi:+.2f}] | {wtl} | {bt} "
                f"| {m['p_pairs']:.4f} | {m['p_seeds']:.4f} |"
            )
        lines.append("")

    # Explicit Compute Cost Breakdown Table
    lines.extend(
        [
            "## 5. 额外计算成本拆解（每 100 回合单次训练均值，CUDA 同步计时，不含评测耗时）",
            "",
            "| 组 | 总训练耗时 (s) | 相对 Oracle 额外耗时 (s) | VLM 评分 (s) | 局部头+核验重标 (ms/ep) | 优先回放队列 (ms/ep) | TD 权重计算 (ms/ep) | 优先注入样本数 | TD 权重均值 (`TP / FP`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        a = overall[arm]
        code, _, _ = ARM_META[arm]
        tw_tp = _fmt(a["td_weight_tp_mean"], 3)
        tw_fp = _fmt(a["td_weight_fp_mean"], 3)
        lines.append(
            f"| **{code}** (`{arm}`) | {a['train_total_s_mean']:.1f} | {a['extra_vs_oracle_s_mean']:+.1f} "
            f"| {a['vlm_score_s_mean']:.1f} | {a['head_audit_ms_ep_mean']:.2f} "
            f"| {a['priority_queue_ms_ep_mean']:.2f} | {a['td_weight_ms_ep_mean']:.2f} "
            f"| {a['priority_injected_mean']:.0f} | {tw_tp} / {tw_fp} |"
        )
    lines.append("")

    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=runner.OUT_DEFAULT)
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args()
    summary = summarize(args.root, args.tasks, args.seeds)
    print(
        f"Summarized {summary['n_pairs']} paired runs into {args.root / 'summary.json'} and {args.root / 'README.md'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
