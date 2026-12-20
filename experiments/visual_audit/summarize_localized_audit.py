"""Unified statistical aggregator for the localized Correction Head, relative gain fragility,
and multi-task x multi-seed closed-loop comparison against strong baselines (IDRL & Error Risk).

Validates offline (`offline_comparison.json`, `fragility_warning.csv`) and all 15 paired live
closed-loop runs (`place_in_bin`, `usb_insertion`, `push_cube` x 5 seeds), then writes:
  - results/localized_gain_audit/summary.json
  - results/localized_gain_audit/README.md
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cover.paths import RESULTS_DIR

TASKS: tuple[str, ...] = ("place_in_bin", "usb_insertion", "push_cube")
SEEDS: tuple[int, ...] = (251, 257, 263, 269, 271)
LIVE_ARMS: tuple[str, ...] = ("static", "orig_risk", "risk", "idrl", "fragility")
LIVE_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("risk", "orig_risk", "Goal 1 闭环隔离：局部修正头 vs 原始全局头（同用 Error Risk）"),
    ("fragility", "orig_risk", "端到端提升：局部头 + Fragility vs 原始全局头 + Error Risk"),
    ("fragility", "idrl", "Goal 3 对决 1：Fragility vs IDRL（同局部修正头）"),
    ("fragility", "risk", "Goal 3 对决 2：Fragility vs Error Risk（同局部修正头）"),
    ("idrl", "risk", "强基线互比：IDRL vs Error Risk（同局部修正头）"),
    ("fragility", "static", "在线核验价值：Fragility (4次核验) vs Static (0次核验)"),
)


def _exact_sign_flip_pvalue(diffs: Sequence[float]) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return 1.0
    obs = abs(float(arr.mean()))
    if obs <= 1e-12:
        return 1.0
    bits = ((np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
    signs = 2.0 * bits - 1.0
    means = np.abs((signs @ arr) / float(n))
    return float(np.mean(means >= obs - 1e-12))


def _bootstrap_ci(diffs: Sequence[float], *, n_boot: int = 10000, seed: int = 2026) -> list[float]:
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return [float(lo), float(hi)]


def validate_live_docs(docs_by_pair: dict[tuple[str, int], dict[str, Any]]) -> None:
    revs: set[tuple[str, str, str]] = set()
    for (task, seed), d in sorted(docs_by_pair.items()):
        if d.get("task") != task or int(d.get("seed", -1)) != seed:
            raise ValueError(f"Mismatched task/seed in {task} seed {seed}")
        if list(d.get("arms", {}).keys()) != list(LIVE_ARMS):
            raise ValueError(f"Missing live arms in {task} seed {seed}")
        revs.add((str(d["source"]), str(d["runner_sha"]), str(d["rules_sha"])))

        # Disjoint start checks
        panels = d["audit_panels"]
        p_starts = sum(panels.values(), [])
        base_log = d["arms"]["static"]["log"]
        forbidden = (
            list(d["demo_ids"])
            + list(d["probe_starts"])
            + list(d["held_starts"])
            + list(d["eval_starts"])
            + [int(r["start"]) for r in base_log]
        )
        if len(p_starts) != len(set(p_starts)) or set(p_starts).intersection(forbidden):
            raise ValueError(f"Query panel start overlap in {task} seed {seed}")

        steps = set()
        for arm in LIVE_ARMS:
            ad = d["arms"][arm]
            if ad["log"][:60] != base_log[:60]:
                raise ValueError(f"ep 1..60 prefix mismatch on {task} seed {seed} arm {arm}")
            if [r["start"] for r in ad["log"]] != [r["start"] for r in base_log]:
                raise ValueError(f"Rollout start schedule mismatch on {task} seed {seed} arm {arm}")
            if any(r["interventions"] for r in ad["log"][60:]):
                raise ValueError(f"Unexpected intervention after ep 60 on {task} seed {seed} arm {arm}")
            if ad["queries"] != (0 if arm == "static" else 4):
                raise ValueError(f"Unexpected query count on {task} seed {seed} arm {arm}")
            steps.add(int(ad["actor_steps"]))
        if len(steps) != 1:
            raise ValueError(f"Actor step count mismatch across arms in {task} seed {seed}")

    if len(revs) != 1:
        raise ValueError(f"Mixed source/runner/rules revisions across live runs: {revs}")


def _live_event_metrics(events: Sequence[dict[str, Any]]) -> dict[str, float]:
    n = len(events)
    mae = 100.0 * sum(abs(float(e["eval_after"]) - float(e["true_gap"])) for e in events) / n
    false_c = sum(int(float(e["eval_after"]) > 1e-9 and float(e["true_gap"]) <= 1e-9) for e in events)
    opp_c = sum(int(float(e["eval_after"]) > 1e-9 and float(e["true_gap"]) < -1e-9) for e in events)
    miss_c = sum(int(float(e["eval_after"]) <= 1e-9 and float(e["true_gap"]) > 1e-9) for e in events)
    sat0_c = sum(int(e.get("eval_sat0_after", 0)) for e in events)
    rec_c = sum(int(e.get("eval_rec_drop_after", 0)) for e in events)
    rk_nz = sum(int(abs(float(e["true_gap"])) > 1e-9) for e in events)
    rk_ok = sum(
        int(
            (float(e["eval_after"]) > 1e-9 and float(e["true_gap"]) > 1e-9)
            or (float(e["eval_after"]) < -1e-9 and float(e["true_gap"]) < -1e-9)
        )
        for e in events
        if abs(float(e["true_gap"])) > 1e-9
    )
    wrong_hits = sum(int(e["predicted"] != e["label"]) for e in events if "label" in e)
    return {
        "after_mae_pp": float(mae),
        "after_false": float(false_c),
        "after_opposite": float(opp_c),
        "after_missed": float(miss_c),
        "after_sat0": float(sat0_c),
        "after_rec_drop": float(rec_c),
        "rank_ok": float(rk_ok),
        "rank_nonzero": float(rk_nz),
        "wrong_hits": float(wrong_hits),
    }


def _aggregate_live_arm(docs: Sequence[dict[str, Any]], arm: str) -> dict[str, Any]:
    rows = [d["arms"][arm] for d in docs]
    ev_stats = [_live_event_metrics(r["events"]) for r in rows]
    held_sum = sum(int(r["held"]["terminal"]) for r in rows)
    held_n = sum(int(r["held"]["n"]) for r in rows)
    probe_sum = sum(int(r["probe"]) for r in rows)
    probe_n = sum(int(r["probe_n"]) for r in rows)
    last5_sum = sum(int(r["last5"]) for r in rows)
    last5_n = sum(int(r["last5_n"]) for r in rows)
    auto_sum = sum(int(r["autonomous"]) for r in rows)
    auto_n = sum(int(r["autonomous_n"]) for r in rows)
    fp_sum = sum(int(r["fp"]) for r in rows)
    fn_sum = sum(int(r["fn"]) for r in rows)
    q_sum = sum(int(r["queries"]) for r in rows)
    rk_ok = sum(s["rank_ok"] for s in ev_stats)
    rk_nz = sum(s["rank_nonzero"] for s in ev_stats)

    return {
        "n_runs": len(rows),
        "head_mode": rows[0]["head_mode"],
        "selector": rows[0]["selector"],
        "queries_total": q_sum,
        "wrong_hits_total": int(sum(s["wrong_hits"] for s in ev_stats)),
        "held_sum": held_sum,
        "held_n": held_n,
        "held_rate": float(held_sum / held_n),
        "probe_sum": probe_sum,
        "probe_n": probe_n,
        "probe_rate": float(probe_sum / probe_n),
        "last5_sum": last5_sum,
        "last5_n": last5_n,
        "last5_rate": float(last5_sum / last5_n),
        "auto_sum": auto_sum,
        "auto_n": auto_n,
        "auto_rate": float(auto_sum / auto_n),
        "tail_fp": fp_sum,
        "tail_fn": fn_sum,
        "after_mae_pp": float(np.mean([s["after_mae_pp"] for s in ev_stats])),
        "after_false": int(sum(s["after_false"] for s in ev_stats)),
        "after_opposite": int(sum(s["after_opposite"] for s in ev_stats)),
        "after_missed": int(sum(s["after_missed"] for s in ev_stats)),
        "after_sat0": int(sum(s["after_sat0"] for s in ev_stats)),
        "after_rec_drop": int(sum(s["after_rec_drop"] for s in ev_stats)),
        "strict_rank_acc": float(rk_ok / rk_nz) if rk_nz > 0 else 0.0,
        "n_events": int(sum(len(r["events"]) for r in rows)),
    }


def _extract_live_metric(doc: dict[str, Any], arm: str, metric: str) -> float:
    ad = doc["arms"][arm]
    ev = _live_event_metrics(ad["events"])
    if metric == "last5_pp":
        return 100.0 * float(ad["last5"]) / float(ad["last5_n"])
    if metric == "held_pp":
        return 100.0 * float(ad["held"]["terminal"]) / float(ad["held"]["n"])
    if metric == "probe_pp":
        return 100.0 * float(ad["probe"]) / float(ad["probe_n"])
    if metric == "tail_fp":
        return float(ad["fp"])
    if metric == "tail_fn":
        return float(ad["fn"])
    if metric == "after_mae_pp":
        return float(ev["after_mae_pp"])
    if metric == "after_sat0":
        return float(ev["after_sat0"])
    if metric == "after_false":
        return float(ev["after_false"])
    raise ValueError(f"Unknown live metric: {metric}")


def _compute_live_contrast(
    docs_by_pair: dict[tuple[str, int], dict[str, Any]],
    arm_a: str,
    arm_b: str,
    label: str,
) -> dict[str, Any]:
    metrics = ("last5_pp", "held_pp", "probe_pp", "tail_fp", "tail_fn", "after_mae_pp", "after_sat0")
    out_m: dict[str, Any] = {}
    for m in metrics:
        all_diffs: list[float] = []
        per_task: dict[str, Any] = {}
        for t in TASKS:
            td = [
                _extract_live_metric(docs_by_pair[(t, s)], arm_a, m)
                - _extract_live_metric(docs_by_pair[(t, s)], arm_b, m)
                for s in SEEDS
            ]
            all_diffs.extend(td)
            per_task[t] = {
                "mean": float(np.mean(td)),
                "win": sum(1 for x in td if x > 1e-9),
                "tie": sum(1 for x in td if abs(x) <= 1e-9),
                "loss": sum(1 for x in td if x < -1e-9),
            }
        seed_avgs = [
            float(
                np.mean(
                    [
                        _extract_live_metric(docs_by_pair[(t, s)], arm_a, m)
                        - _extract_live_metric(docs_by_pair[(t, s)], arm_b, m)
                        for t in TASKS
                    ]
                )
            )
            for s in SEEDS
        ]
        out_m[m] = {
            "mean": float(np.mean(all_diffs)),
            "boot95_ci": _bootstrap_ci(all_diffs),
            "win": sum(1 for x in all_diffs if x > 1e-9),
            "tie": sum(1 for x in all_diffs if abs(x) <= 1e-9),
            "loss": sum(1 for x in all_diffs if x < -1e-9),
            "p_15pairs": _exact_sign_flip_pvalue(all_diffs),
            "p_5seeds": _exact_sign_flip_pvalue(seed_avgs),
            "per_task": per_task,
        }
    return {"arm_a": arm_a, "arm_b": arm_b, "label": label, "metrics": out_m}


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{100.0 * v:.1f}%"


def build_readme(summary: dict[str, Any], offline: dict[str, Any], warn_rows: list[dict[str, Any]]) -> str:
    live_all = summary["live"]["overall"]
    live_by_task = summary["live"]["by_task"]
    live_contrasts = summary["live"]["contrasts"]

    lines = [
        "# 局部修正头、策略增益相对脆弱性与强基线（IDRL / Error Risk）跨任务验证报告",
        "",
        "本报告统一汇总三项研究目标的离线（`case` 12 折 + `main` 5×5=300 折 + `demo` 3×5=180 折，各含 10 次随机重划分）与闭环双相机视觉 SAC（3 任务 × 5 种子 = 15 配对 / 75 次运行）实验结果。",
        "",
        "---",
        "",
        "## 一、目标 1：Correction Head 局部修正能力改进（多尺度 `linear+RBF` 核 + 正例召回保护共形阈值）",
        "",
        "### 1.1 离线 10 次重划分对照（消除全零坍缩 `sat0`、恢复真实退步 `rec_drop`、保留真实策略排序）",
        "",
        "| 探针库 | 头模式 | 七检查点 Kendall τ / Top-1 遗憾 / 全对排序 | 方法 | `MAE (pp)` | 错报 `false` | 反向 `opp` | 全零坍缩 `sat0` | 真实退步检出 `rec` | 严格排序准确率 | `FP / FN` |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bank in ("case", "main", "demo"):
        for hm in ("orig_global", "localized"):
            r = offline[bank][hm]
            mc = r["multi_ckpt_ranking"]
            mc_str = f"{mc['kendall_tau_b_mean']:.3f} / {mc['top1_regret_pp']:.2f}pp / {_pct(mc['all_pairs_strict_acc'])}"
            ms = r["resplit_mean"]["methods"]
            for idx, m in enumerate(("risk", "idrl", "cf", "fragility")):
                st = ms[m]
                lines.append(
                    f"| `{bank}` | `{hm}` | {mc_str if idx == 0 else ''} | `{m}` | "
                    f"{st['mae_pp']:.2f} | {st['false']:.1f} | {st['opposite']:.1f} | "
                    f"**{st['saturated_zero']:.1f}** | {st['recovered_drop']:.1f} | "
                    f"**{_pct(st['strict_rank_acc'])}** | {st['fp']:.0f} / {st['fn']:.0f} |"
                )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 二、目标 2：策略增益相对脆弱性验证（单次核验消除比例 + 排序保留 vs 全零坍缩拆解）",
            "",
            "### 2.1 一次核验消除多少比例的预测提升（主划分 `fixed`，拆分为“有效保留历史正例的消除” vs “全零坍缩伪消除”）",
            "",
            "| 探针库 / 头模式 | 方法 | 虚假提升总消除% (`有效%` + `坍缩%`) | 虚假提升完全消除率 | 真实退步反转率 | 真实提升保留% (存活率) | 选择性差值 `有效虚假−真实 (pp)` |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for bank in ("main", "demo"):
        for hm in ("orig_global", "localized"):
            fr = offline[bank][hm]["fragility_fixed"]["by_method"]
            for m in ("risk", "idrl", "cf", "fragility", "uniform"):
                bm = fr[m]
                fc, sd, tc = bm["false_claims"], bm["strict_drops"], bm["true_claims"]
                lines.append(
                    f"| `{bank}` / `{hm}` | `{m}` | "
                    f"{fc['elim_pct']:.1f}% (**{fc['valid_elim_pct']:.1f}%** + {fc['collapsed_elim_pct']:.1f}%) | "
                    f"{fc['eradicated_rate']:.1f}% | {sd['reversal_rate']:.1f}% | "
                    f"{bm['true_retention_pct']:.1f}% ({tc['survival_rate']:.1f}%) | "
                    f"{bm['valid_selectivity_gap_pp']:+.1f} pp |"
                )

    lines.extend(
        [
            "",
            "### 2.2 核验前相对脆弱性预警 AUROC（任务分层、按训练种子整组重采样 95% CI）",
            "",
            "| 探针库 / 头模式 | 判别目标 | `anchor_safe_fragility` | `cf_fraction` | `cf_abs` | `risk` | `idrl` | `small_gain` |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    warn_map = {(r["bank"], r["head_mode"], r["criterion"], r["signal"]): r for r in warn_rows}
    for bank in ("main", "demo"):
        for hm in ("orig_global", "localized"):
            for crit in ("nonpositive", "strict_drop"):
                cells = []
                for sig in ("anchor_safe_fragility", "cf_fraction", "cf_abs", "risk", "idrl", "small_gain"):
                    row = warn_map.get((bank, hm, crit, sig))
                    cells.append(f"{float(row['auc']):.3f} [{float(row['ci_lo']):.2f},{float(row['ci_hi']):.2f}]" if row else "—")
                lines.append(f"| `{bank}` / `{hm}` | `{crit}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、目标 3：闭环双相机视觉 SAC 跨任务 × 跨种子对照（IDRL 与 Error Risk 为强基线）",
            "",
            f"- **配置**：任务 `{list(TASKS)}` × 种子 `{list(SEEDS)}` = **15 组严格配对分叉（75 次 100 回合闭环 SAC）**；共享前 60 回合，后 40 回合无接管，在第 `60, 70, 80, 90` 轮各做 1 次独立 12 起点配对面板核验（共 4 次在线核验，只改未来奖励）。",
            "",
            "### 3.1 三任务汇总（15 配对合计：留出 `180` / 探针 `360` / 末 5 轮 `675` / 尾 40 轮自主 `600` / 60 次核验面板）",
            "",
            "| 方法 | 奖励头 / 选样 | 末 5 轮评估 (`675`) | 最终留出 (`180`) | 最终探针 (`360`) | 尾 40 轮 `FP / FN` | 核验后 `MAE (pp)` | 错报 / 反向 | 全零坍缩 `sat0` | 严格排序准确率 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in LIVE_ARMS:
        d = live_all[arm]
        lines.append(
            f"| `{arm}` | `{d['head_mode']}` / `{d['selector']}` | "
            f"{d['last5_sum']}/{d['last5_n']} (**{_pct(d['last5_rate'])}**) | "
            f"{d['held_sum']}/{d['held_n']} (**{_pct(d['held_rate'])}**) | "
            f"{d['probe_sum']}/{d['probe_n']} (**{_pct(d['probe_rate'])}**) | "
            f"**{d['tail_fp']} / {d['tail_fn']}** | "
            f"**{d['after_mae_pp']:.2f}** | "
            f"{d['after_false']} / {d['after_opposite']} | "
            f"**{d['after_sat0']}/{d['n_events']}** | "
            f"{_pct(d['strict_rank_acc'])} |"
        )

    lines.extend(
        [
            "",
            "### 3.2 分任务闭环明细（每任务 5 种子：留出 `60` / 探针 `120` / 末 5 轮 `225`）",
            "",
            "| 任务 | 方法 | 末 5 轮评估 | 最终留出 | 最终探针 | 尾 40 轮 `FP / FN` | 核验后 `MAE (pp)` | `sat0` |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for t in TASKS:
        for arm in LIVE_ARMS:
            d = live_by_task[t][arm]
            lines.append(
                f"| `{t}` | `{arm}` | {_pct(d['last5_rate'])} ({d['last5_sum']}/{d['last5_n']}) | "
                f"{_pct(d['held_rate'])} ({d['held_sum']}/{d['held_n']}) | "
                f"{_pct(d['probe_rate'])} ({d['probe_sum']}/{d['probe_n']}) | "
                f"{d['tail_fp']} / {d['tail_fn']} | {d['after_mae_pp']:.2f} | {d['after_sat0']}/{d['n_events']} |"
            )

    lines.extend(
        [
            "",
            "### 3.3 严格配对统计检验（15 对 `(task, seed)` 精确符号翻转 `2^15` + 5 独立种子均值 `2^5`）",
            "",
        ]
    )
    m_labels = [
        ("last5_pp", "末 5 轮评估 (pp)"),
        ("held_pp", "最终留出 (pp)"),
        ("probe_pp", "最终探针 (pp)"),
        ("tail_fp", "尾 40 轮 FP (条/次)"),
        ("tail_fn", "尾 40 轮 FN (条/次)"),
        ("after_mae_pp", "核验后 MAE (pp)"),
        ("after_sat0", "全零坍缩 sat0 (次/运行)"),
    ]
    for c in live_contrasts.values():
        lines.extend(
            [
                f"#### `{c['arm_a']}` − `{c['arm_b']}`：{c['label']}",
                "",
                "| 指标 | 配对均值差 | 95% Bootstrap CI | 胜/平/负 (`15`对) | 分任务均值差 (`bin` / `usb` / `push`) | `p(15对)` | `p(5种子)` |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mk, mname in m_labels:
            md = c["metrics"][mk]
            ci = md["boot95_ci"]
            pt = " / ".join(f"{md['per_task'][t]['mean']:+.2f}" for t in TASKS)
            lines.append(
                f"| {mname} | **{md['mean']:+.2f}** | [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
                f"{md['win']}/{md['tie']}/{md['loss']} | {pt} | "
                f"{md['p_15pairs']:.4f} | {md['p_5seeds']:.4f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS_DIR / "localized_gain_audit")
    args = parser.parse_args()

    offline = json.loads((args.root / "offline_comparison.json").read_text(encoding="utf-8"))
    warn_rows: list[dict[str, Any]] = []
    with (args.root / "fragility_warning.csv").open("r", encoding="utf-8") as f:
        warn_rows = list(csv.DictReader(f))

    docs_by_pair: dict[tuple[str, int], dict[str, Any]] = {}
    docs_all: list[dict[str, Any]] = []
    for t in TASKS:
        for s in SEEDS:
            p = args.root / "live" / t / f"{t}_seed{s}.json"
            if not p.is_file():
                raise FileNotFoundError(f"Missing live run: {p}")
            doc = json.loads(p.read_text(encoding="utf-8"))
            docs_by_pair[(t, s)] = doc
            docs_all.append(doc)

    validate_live_docs(docs_by_pair)

    live_summary = {
        "tasks": list(TASKS),
        "seeds": list(SEEDS),
        "arms": list(LIVE_ARMS),
        "n_pairs": len(docs_all),
        "overall": {a: _aggregate_live_arm(docs_all, a) for a in LIVE_ARMS},
        "by_task": {
            t: {a: _aggregate_live_arm([docs_by_pair[(t, s)] for s in SEEDS], a) for a in LIVE_ARMS}
            for t in TASKS
        },
        "contrasts": {
            f"{a}_minus_{b}": _compute_live_contrast(docs_by_pair, a, b, lbl)
            for a, b, lbl in LIVE_CONTRASTS
        },
    }

    full_summary = {
        "offline": offline,
        "warnings": warn_rows,
        "live": live_summary,
    }
    (args.root / "summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.root / "README.md").write_text(build_readme(full_summary, offline, warn_rows), encoding="utf-8")
    print(f"Wrote {args.root / 'summary.json'} and {args.root / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
