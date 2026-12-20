"""Cross-task paired statistical aggregator for the 3-task x 5-seed visual SAC historical-relabeling ablation.

Loads strictly paired fork runs from:
  results/visual_relabel_ablation_5seeds/{usb_insertion,place_in_bin,push_cube}/

Validates exact protocol parity, shared ep-1..prefix observations, and arm invariants,
then writes:
  - results/visual_relabel_ablation_5seeds/summary.json
  - results/visual_relabel_ablation_5seeds/README.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cover.paths import RESULTS_DIR

TASKS: tuple[str, ...] = ("usb_insertion", "place_in_bin", "push_cube")
SEEDS: tuple[int, ...] = (251, 257, 263, 269, 271)
ARMS: tuple[str, ...] = (
    "gated_future_only",
    "gated_purge",
    "gated_confirmed",
    "error_risk_gated",
)
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("error_risk_gated", "gated_future_only", "总历史重标效应（完整 CoVeR vs 只修未来）"),
    ("gated_confirmed", "gated_future_only", "前缀重标 + 确认直写效应（无在线外溢 vs 只修未来）"),
    ("error_risk_gated", "gated_confirmed", "纯在线方向性外溢效应（完整 CoVeR vs 仅前缀+确认直写）"),
    ("error_risk_gated", "gated_purge", "完整 CoVeR 历史重标 vs 朴素清空未核验前缀"),
    ("gated_confirmed", "gated_purge", "前缀 CoVeR 重标 vs 前缀朴素清空（均无在线外溢）"),
)


def _pool_cls(items: Sequence[dict[str, Any] | None]) -> dict[str, Any]:
    valid = [x for x in items if x is not None]
    tp = sum(int(x["tp"]) for x in valid)
    fp = sum(int(x["fp"]) for x in valid)
    fn = sum(int(x["fn"]) for x in valid)
    tn = sum(int(x["tn"]) for x in valid)
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr": fpr,
        "recall": recall,
        "precision": precision,
        "f1": f1,
    }


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def _fmt(val: float | None, digits: int = 2) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _exact_sign_flip_pvalue(diffs: Sequence[float]) -> float:
    """Exact two-sided paired sign-flip permutation p-value over all 2^n sign assignments."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return 1.0
    if n > 20:
        raise ValueError(f"Exact sign-flip enumeration too large for n={n}")
    obs = abs(float(arr.mean()))
    if obs <= 1e-12:
        return 1.0
    # Enumerate all 2^n sign vectors in numpy
    bits = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
    signs = 2.0 * bits - 1.0
    means = np.abs((signs @ arr) / float(n))
    return float(np.mean(means >= obs - 1e-12))


def _bootstrap_ci(diffs: Sequence[float], *, n_boot: int = 10000, seed: int = 2026) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def validate_runs(docs: Sequence[dict[str, Any]], tasks: Sequence[str], seeds: Sequence[int]) -> None:
    """Enforce exact protocol parity, shared prefixes, and future_only / purge invariants."""
    expected_pairs = {(t, s) for t in tasks for s in seeds}
    seen_pairs: set[tuple[str, int]] = set()
    by_task_proto: dict[str, dict[str, Any]] = {}
    cross_task_shared: dict[str, Any] | None = None

    for d in docs:
        task = str(d["task"])
        seed = int(d["seed"])
        proto = d["protocol"]
        if proto.get("task") != task or int(proto.get("seed", -1)) != seed:
            raise ValueError(f"Protocol task/seed mismatch at {task} seed={seed}")
        if (task, seed) in seen_pairs:
            raise ValueError(f"Duplicate run for {(task, seed)}")
        seen_pairs.add((task, seed))

        if not proto.get("source_sha256"):
            raise ValueError(f"Missing source_sha256 at {task} seed={seed}")
        if list(proto.get("arms", [])) != list(ARMS):
            raise ValueError(f"Unexpected arms at {task} seed={seed}: {proto.get('arms')}")

        spec = {k: v for k, v in proto.items() if k != "seed"}
        if by_task_proto.setdefault(task, spec) != spec:
            raise ValueError(f"Mixed protocol within task {task} at seed={seed}")

        shared = {
            k: v
            for k, v in spec.items()
            if k not in ("task", "cutoff", "calibration_sha256", "updates")
        }
        if cross_task_shared is not None and cross_task_shared != shared:
            raise ValueError(f"Cross-task protocol drift at {task} seed={seed}")
        cross_task_shared = shared

        prefix = int(d["prefix"])
        fields = ("ep", "start", "raw", "score", "truth", "interventions")
        ref_prefix = None
        for arm in ARMS:
            ad = d["arms"][arm]
            rows = ad["log"][:prefix]
            sig = [tuple(r[f] for f in fields) for r in rows]
            if len(rows) != prefix or (ref_prefix is not None and sig != ref_prefix):
                raise ValueError(f"Prefix mismatch at {task} seed={seed} arm={arm}")
            ref_prefix = sig

        # Verify arm-specific invariants
        fut = d["arms"]["gated_future_only"]
        if fut.get("prefix_relabel_mode") != "keep":
            raise ValueError(f"Expected keep prefix mode on gated_future_only ({task} seed={seed})")
        if sum(int(v) for v in fut["retro_totals"].values()) != 0:
            raise ValueError(f"Non-zero retro edits on gated_future_only ({task} seed={seed})")
        if any(r["replay_final"] != r["raw"] for r in fut["log"][:prefix]):
            raise ValueError(f"Prefix replay altered on gated_future_only ({task} seed={seed})")
        if any(ev.get("changed_buffer_label") for ev in fut["query_events"]):
            raise ValueError(f"Buffer label changed on gated_future_only ({task} seed={seed})")

        prg = d["arms"]["gated_purge"]
        if prg.get("prefix_relabel_mode") != "purge":
            raise ValueError(f"Expected purge prefix mode on gated_purge ({task} seed={seed})")
        # A prefix row can be explicitly verified later while still in the audit window.
        aud_eps = set(int(e) for e in d["prefix_audit_episodes"])
        aud_eps.update(int(ev["queried_ep"]) for ev in prg["query_events"])
        for r in prg["log"][:prefix]:
            exp = int(r["truth"]) if int(r["ep"]) in aud_eps else 0
            if int(r["replay_final"]) != exp:
                raise ValueError(f"Purge prefix invariant failed at {task} seed={seed} ep={r['ep']}")

    if seen_pairs != expected_pairs:
        raise ValueError(f"Missing or unexpected (task, seed) pairs: {expected_pairs ^ seen_pairs}")


def _aggregate_arm(docs: Sequence[dict[str, Any]], arm: str) -> dict[str, Any]:
    rows = [d["arms"][arm] for d in docs]
    ep_str = str(docs[0]["episodes"])

    eval_sum = sum(int(r["eval_last5_sum"]) for r in rows)
    eval_n = sum(int(r["eval_last5_n"]) for r in rows)
    held_sum = sum(int(r["held"][ep_str]["terminal"]) for r in rows)
    held_n = sum(int(r["held"][ep_str]["n"]) for r in rows)
    probe_sum = sum(int(r["probe_final_success"]["terminal"]) for r in rows)
    probe_n = sum(int(r["probe_final_success"]["n"]) for r in rows)
    auto_sum = sum(int(r["autonomous_train_succ"]) for r in rows)
    auto_n = sum(int(r["autonomous_train_n"]) for r in rows)

    q_total = sum(int(r["online_queries"]) for r in rows)
    q_fixed = sum(int(r["query_errors_fixed"]) for r in rows)

    same_pairs = [p for r in rows for p in r["same_head_progress"]["pairs"]]
    sh_mae_pp = float(100.0 * np.mean([p["ver_ae"] for p in same_pairs])) if same_pairs else None
    sh_fp = sum(int(p["ver_false_progress"]) for p in same_pairs)

    return {
        "n_runs": len(rows),
        "prefix_relabel_mode": rows[0]["prefix_relabel_mode"],
        "settings": rows[0]["settings"],
        "online_queries_total": q_total,
        "online_queries_mean": float(q_total / len(rows)),
        "query_errors_fixed_total": q_fixed,
        "query_hit_rate": float(q_fixed / q_total) if q_total > 0 else None,
        "eval_last5_sum": eval_sum,
        "eval_last5_n": eval_n,
        "eval_last5_rate": float(eval_sum / eval_n),
        "held_final_sum": held_sum,
        "held_final_n": held_n,
        "held_final_rate": float(held_sum / held_n),
        "probe_final_sum": probe_sum,
        "probe_final_n": probe_n,
        "probe_final_rate": float(probe_sum / probe_n),
        "late_auto_sum": auto_sum,
        "late_auto_n": auto_n,
        "late_auto_rate": float(auto_sum / auto_n) if auto_n > 0 else None,
        "prefix_after": _pool_cls([r["prefix_after_metrics"] for r in rows]),
        "final_replay_all": _pool_cls([r["final_replay_all_metrics"] for r in rows]),
        "final_replay_online": _pool_cls([r["final_replay_online_metrics"] for r in rows]),
        "retro_totals": {
            k: sum(int(r["retro_totals"][k]) for r in rows)
            for k in ("revoked_fp", "revoked_tp", "restored_tp", "restored_fp")
        },
        "probe_all_ver": _pool_cls([r["probe_all_ver_metrics"] for r in rows]),
        "probe_all_raw": _pool_cls([r["probe_all_raw_metrics"] for r in rows]),
        "same_head_progress": {
            "n_pairs": len(same_pairs),
            "mae_pp": sh_mae_pp,
            "false_progress": sh_fp,
        },
    }


def _extract_run_metric(doc: dict[str, Any], arm: str, metric: str) -> float:
    ad = doc["arms"][arm]
    ep_str = str(doc["episodes"])
    if metric == "eval_last5_pp":
        return 100.0 * float(ad["eval_last5_sum"]) / float(ad["eval_last5_n"])
    if metric == "held100_pp":
        return 100.0 * float(ad["held"][ep_str]["terminal"]) / float(ad["held"][ep_str]["n"])
    if metric == "probe100_pp":
        return 100.0 * float(ad["probe_final_success"]["terminal"]) / float(ad["probe_final_success"]["n"])
    if metric == "replay_all_fp":
        return float(ad["final_replay_all_metrics"]["fp"])
    if metric == "replay_all_fn":
        return float(ad["final_replay_all_metrics"]["fn"])
    raise ValueError(f"Unknown metric: {metric}")


def _replay_diverged(doc: dict[str, Any], arm_a: str, arm_b: str) -> bool:
    la = doc["arms"][arm_a]["log"]
    lb = doc["arms"][arm_b]["log"]
    return any(
        int(ra["replay_final"]) != int(rb["replay_final"]) or int(ra["reward"]) != int(rb["reward"])
        for ra, rb in zip(la, lb, strict=True)
    )


def _compute_contrast(
    docs_by_pair: dict[tuple[str, int], dict[str, Any]],
    tasks: Sequence[str],
    seeds: Sequence[int],
    arm_a: str,
    arm_b: str,
    label: str,
) -> dict[str, Any]:
    metrics = ("eval_last5_pp", "held100_pp", "probe100_pp", "replay_all_fp", "replay_all_fn")
    div_by_task = {
        t: sum(1 for s in seeds if _replay_diverged(docs_by_pair[(t, s)], arm_a, arm_b))
        for t in tasks
    }
    out_metrics: dict[str, Any] = {}
    for m in metrics:
        all_diffs: list[float] = []
        per_task: dict[str, Any] = {}
        for t in tasks:
            tdiffs = [
                _extract_run_metric(docs_by_pair[(t, s)], arm_a, m)
                - _extract_run_metric(docs_by_pair[(t, s)], arm_b, m)
                for s in seeds
            ]
            all_diffs.extend(tdiffs)
            wins = sum(1 for x in tdiffs if x > 1e-9)
            losses = sum(1 for x in tdiffs if x < -1e-9)
            ties = len(tdiffs) - wins - losses
            per_task[t] = {
                "mean": float(np.mean(tdiffs)),
                "diffs_by_seed": {str(s): float(v) for s, v in zip(seeds, tdiffs, strict=True)},
                "win": wins,
                "tie": ties,
                "loss": losses,
            }

        seed_avgs = [
            float(
                np.mean(
                    [
                        _extract_run_metric(docs_by_pair[(t, s)], arm_a, m)
                        - _extract_run_metric(docs_by_pair[(t, s)], arm_b, m)
                        for t in tasks
                    ]
                )
            )
            for s in seeds
        ]
        wins_all = sum(1 for x in all_diffs if x > 1e-9)
        losses_all = sum(1 for x in all_diffs if x < -1e-9)
        ties_all = len(all_diffs) - wins_all - losses_all
        ci_lo, ci_hi = _bootstrap_ci(all_diffs, n_boot=10000, seed=2026)

        out_metrics[m] = {
            "mean": float(np.mean(all_diffs)),
            "median": float(np.median(all_diffs)),
            "boot95_ci": [ci_lo, ci_hi],
            "win": wins_all,
            "tie": ties_all,
            "loss": losses_all,
            "p_signflip_15pairs": _exact_sign_flip_pvalue(all_diffs),
            "p_signflip_5seeds": _exact_sign_flip_pvalue(seed_avgs),
            "seed_3task_means": {str(s): float(v) for s, v in zip(seeds, seed_avgs, strict=True)},
            "per_task": per_task,
        }

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "label": label,
        "replay_diverged_total": int(sum(div_by_task.values())),
        "replay_diverged_n": len(tasks) * len(seeds),
        "replay_diverged_by_task": div_by_task,
        "metrics": out_metrics,
    }


def build_readme(summary: dict[str, Any]) -> str:
    tasks = summary["tasks"]
    seeds = summary["seeds"]
    overall = summary["overall"]
    by_task = summary["by_task"]
    contrasts = summary["contrasts"]

    lines = [
        "# 双相机视觉 SAC 历史重标严格配对消融报告（3 任务 × 5 种子 = 15 配对 / 60 次运行）",
        "",
        f"- **任务**：`{tasks}`；**种子**：`{seeds}`（每任务 5 个独立种子，共 15 个严格配对分叉、60 次 100 回合双相机 `128×128` RGB + 本体感知 RLPD SAC 运行）。",
        "- **严格控制变量**：同 `(task, seed)` 下 4 组从完全相同的第 12 轮共享前缀（`ep 1..12`）、同一批 6 条无偏前缀核验标签、同一个初始验证头 `base_ver`，以及同一个在线 `error_risk_gated` 核验控制器（`risk_threshold=0.35, min_gap=5, online_budget=8, window_size=10`）出发，**仅改变历史回放池重标策略**：",
        "  1. `gated_future_only`：`prefix=keep` + `online=future_only`（只更新验证器预测未来，对前缀和在线回放池做 **0 次** 改写）。",
        "  2. `gated_purge`：`prefix=purge`（前缀 6 条已核验写真值、未核验 6 条清零为 `0`）+ `online=confirmed_only`（在线仅写当条已核验真值，零外溢）。",
        "  3. `gated_confirmed`：`prefix=relabel`（CoVeR 重标前缀）+ `online=confirmed_only`（在线仅写当条已核验真值，零外溢）。",
        "  4. `error_risk_gated`：`prefix=relabel` + `online=directional`（完整 CoVeR 历史重标：前缀重标 + 在线方向性回溯外溢）。",
        "",
        "## 1. 三任务汇总（15 配对运行合计，每组 675 次末 5 轮评估 / 180 次留出 / 360 次终态探针 / 1,500 条回放轨迹）",
        "",
        "| 方法 | 前缀 / 在线策略 | 末 5 轮评估 (`675`) | 最终留出 (`180`) | 最终探针 (`360`) | 后 50 轮自主成功 (`750`) | 在线核验 (命中率) | 终态回放 `FP / FN` | 在线回溯 `撤销FP/TP · 恢复TP/FP` | 探针 `Rec / FPR` | 同头进步 `MAE (pp)` / 假进步 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        d = overall[arm]
        fr = d["final_replay_all"]
        rt = d["retro_totals"]
        pv = d["probe_all_ver"]
        sh = d["same_head_progress"]
        mode_str = f"`{d['prefix_relabel_mode']}` / `{d['settings']['relabel_mode']}`"
        lines.append(
            f"| `{arm}` | {mode_str} | "
            f"{d['eval_last5_sum']}/{d['eval_last5_n']} (**{_pct(d['eval_last5_rate'])}**) | "
            f"{d['held_final_sum']}/{d['held_final_n']} ({_pct(d['held_final_rate'])}) | "
            f"{d['probe_final_sum']}/{d['probe_final_n']} ({_pct(d['probe_final_rate'])}) | "
            f"{d['late_auto_sum']}/{d['late_auto_n']} ({_pct(d['late_auto_rate'])}) | "
            f"{d['online_queries_total']} ({_pct(d['query_hit_rate'])}) | "
            f"**{fr['fp']} / {fr['fn']}** | "
            f"{rt['revoked_fp']}/{rt['revoked_tp']} · {rt['restored_tp']}/{rt['restored_fp']} | "
            f"{_pct(pv['recall'])} / {_pct(pv['fpr'])} | "
            f"{_fmt(sh['mae_pp'])} / {sh['false_progress']}/{sh['n_pairs']} |"
        )

    lines.extend(
        [
            "",
            "## 2. 分任务表现明细（每任务 5 种子：末 5 轮评估 `225` / 留出 `60` / 探针 `120` / 终态回放 `FP/FN`）",
            "",
            "| 任务 | 方法 | 末 5 轮评估 | 最终留出 | 最终探针 | 后 50 轮自主 | 前缀后 `FP/FN` | 终态回放 `FP/FN` | 回溯 `撤销FP/TP · 恢复TP/FP` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for t in tasks:
        for arm in ARMS:
            d = by_task[t][arm]
            pa = d["prefix_after"]
            fr = d["final_replay_all"]
            rt = d["retro_totals"]
            lines.append(
                f"| `{t}` | `{arm}` | "
                f"{_pct(d['eval_last5_rate'])} ({d['eval_last5_sum']}/{d['eval_last5_n']}) | "
                f"{_pct(d['held_final_rate'])} ({d['held_final_sum']}/{d['held_final_n']}) | "
                f"{_pct(d['probe_final_rate'])} ({d['probe_final_sum']}/{d['probe_final_n']}) | "
                f"{d['late_auto_sum']}/{d['late_auto_n']} | "
                f"{pa['fp']}/{pa['fn']} | {fr['fp']}/{fr['fn']} | "
                f"{rt['revoked_fp']}/{rt['revoked_tp']} · {rt['restored_tp']}/{rt['restored_fp']} |"
            )

    lines.extend(
        [
            "",
            "## 3. 严格配对统计检验（15 对 `(task, seed)` 精确符号翻转检验 `2^15` + 5 独立种子均值精确检验 `2^5`）",
            "",
            "> 注：`p(15对)` 把 15 个 `(task, seed)` 配对视为样本（`2^15=32,768` 精确枚举）；`p(5种子)` 先对每个种子求 3 任务均值再做 `2^5=32` 精确枚举（最小可能 p 值为 `1/16=0.0625`），避免夸大跨任务同种子的独立性。",
            "",
        ]
    )

    metric_labels = [
        ("eval_last5_pp", "末 5 轮评估 (pp)"),
        ("held100_pp", "最终留出 (pp)"),
        ("probe100_pp", "最终探针 (pp)"),
        ("replay_all_fp", "终态回放 FP (条/次)"),
        ("replay_all_fn", "终态回放 FN (条/次)"),
    ]
    for key, c in contrasts.items():
        div_detail = ", ".join(f"{t}:{c['replay_diverged_by_task'][t]}/5" for t in tasks)
        lines.extend(
            [
                f"### `{c['arm_a']}` − `{c['arm_b']}`：{c['label']}",
                f"- **实际发生回放标签分歧的配对数**：`{c['replay_diverged_total']}/{c['replay_diverged_n']}`（{div_detail}）",
                "",
                "| 指标 | 配对均值差 | 95% Bootstrap CI (15对) | 胜/平/负 (15对) | 分任务均值差 (`usb` / `bin` / `push`) | `p(15对)` | `p(5种子)` |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m_key, m_name in metric_labels:
            md = c["metrics"][m_key]
            ci = md["boot95_ci"]
            pt = " / ".join(f"{md['per_task'][t]['mean']:+.2f}" for t in tasks)
            lines.append(
                f"| {m_name} | **{md['mean']:+.2f}** | [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
                f"{md['win']}/{md['tie']}/{md['loss']} | {pt} | "
                f"{md['p_signflip_15pairs']:.4f} | {md['p_signflip_5seeds']:.4f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=RESULTS_DIR / "visual_relabel_ablation_5seeds",
        help="Root directory containing per-task visual relabeling ablation outputs.",
    )
    args = parser.parse_args()

    docs: list[dict[str, Any]] = []
    docs_by_pair: dict[tuple[str, int], dict[str, Any]] = {}
    for task in TASKS:
        for seed in SEEDS:
            path = args.root / task / f"{task}_seed{seed}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing run file: {path}")
            doc = json.loads(path.read_text(encoding="utf-8"))
            docs.append(doc)
            docs_by_pair[(task, seed)] = doc

    validate_runs(docs, TASKS, SEEDS)

    overall = {arm: _aggregate_arm(docs, arm) for arm in ARMS}
    by_task = {
        task: {arm: _aggregate_arm([docs_by_pair[(task, s)] for s in SEEDS], arm) for arm in ARMS}
        for task in TASKS
    }
    contrasts = {
        f"{a}_minus_{b}": _compute_contrast(docs_by_pair, TASKS, SEEDS, a, b, label)
        for a, b, label in CONTRASTS
    }

    summary = {
        "tasks": list(TASKS),
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "n_pairs": len(docs),
        "source_sha256": docs[0]["protocol"]["source_sha256"],
        "overall": overall,
        "by_task": by_task,
        "contrasts": contrasts,
    }
    (args.root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.root / "README.md").write_text(build_readme(summary), encoding="utf-8")
    print(f"Wrote {args.root / 'summary.json'} and {args.root / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
