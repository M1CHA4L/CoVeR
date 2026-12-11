"""Render 2x2 PIL chart comparing 5-task x 10-seed Table 1 closed-loop results."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
RANK_DIR = EXP_DIR / "ranking_ablation"
RM_DIR = EXP_DIR / "rm_progression"
for d in (RANK_DIR, RM_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from plot_phase2_budget_split import _draw_grouped_bars, _draw_legend_row  # noqa: E402
from plot_rm_progression import _load_font, _text_size  # noqa: E402
from cover.paths import RESULTS_DIR  # noqa: E402

ARMS = ("oracle", "raw_vlm", "cover_v3", "ood_ppl_fused_dyn_budget")
ARM_STYLE = {
    "oracle": ("Oracle", (100, 116, 139)),
    "raw_vlm": ("Raw VLM", (148, 163, 184)),
    "cover_v3": ("CoVeR 3.0 (q=20)", (37, 99, 235)),
    "ood_ppl_fused_dyn_budget": ("OOD-PPL Budget (q<=20)", (16, 185, 129)),
}
TASK_LABELS = [
    ("usb_insertion", "USB"),
    ("pick_cube", "Pick"),
    ("push_cube", "Push"),
    ("place_in_bin", "Place"),
    ("stack_cube", "Stack*"),
]


def _draw_stacked_queries(
    canvas: Image.Image,
    rect: tuple[int, int, int, int],
    *,
    summary: dict,
    budget_arm: str,
    max_budget: float,
    font_title,
    font_axis,
    font_tick,
    font_val,
) -> None:
    x0, y0, x1, y1 = rect
    pad_l, pad_r, pad_t, pad_b = 132, 32, 62, 86
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((px0, py0, px1, py1), fill=(252, 253, 255, 255), outline=(203, 213, 225, 255), width=2)

    ymax = max(26.0, max_budget + 6.0)
    for k in range(6):
        yv = k * 5.0
        if yv > ymax:
            continue
        yp = py1 - (yv / ymax) * (py1 - py0)
        draw.line((px0, yp, px1, yp), fill=(226, 232, 240, 255), width=1)
        lbl = f"{yv:.0f}"
        tw, th = _text_size(draw, lbl, font_tick)
        draw.text((px0 - tw - 12, yp - th / 2), lbl, fill=(71, 85, 105, 255), font=font_tick)

    # Dashed budget cap line at q = max_budget
    yb = py1 - (max_budget / ymax) * (py1 - py0)
    x_pos = px0 + 4.0
    while x_pos < px1 - 4.0:
        draw.line((x_pos, yb, min(px1 - 2.0, x_pos + 14.0), yb), fill=(220, 38, 38, 190), width=3)
        x_pos += 24.0

    groups = [*TASK_LABELS, ("__overall__", "Overall")]
    n_g = len(groups)
    group_w = (px1 - px0) / n_g
    bar_w = min(74.0, group_w * 0.54)
    col_live = (16, 185, 129)
    col_hist = (37, 99, 235)

    for gi, (tkey, tlbl) in enumerate(groups):
        d = (
            summary["overall_across_tasks"].get(budget_arm)
            if tkey == "__overall__"
            else summary["per_task"].get(tkey, {}).get(budget_arm)
        )
        gx_center = px0 + (gi + 0.5) * group_w
        gw, _ = _text_size(draw, tlbl, font_tick)
        draw.text((gx_center - gw / 2, py1 + 12), tlbl, fill=(51, 65, 85, 255), font=font_tick)
        if not d:
            continue
        live = float(d.get("live_queries_mean") or 0.0)
        hist = float(d.get("hist_queries_mean") or 0.0)
        ep_m = d.get("query_ep_mean_mean")
        tot = live + hist
        bx0, bx1 = gx_center - bar_w / 2, gx_center + bar_w / 2

        y_bot0 = py1
        y_top0 = py1 - (live / ymax) * (py1 - py0)
        draw.rectangle((bx0, y_top0, bx1, y_bot0), fill=(*col_live, 235), outline=(255, 255, 255, 255), width=2)
        if live >= 2.0:
            vtxt = f"{live:.1f}"
            vw, vh = _text_size(draw, vtxt, font_val)
            draw.text(((bx0 + bx1 - vw) / 2, (y_top0 + y_bot0 - vh) / 2), vtxt, fill=(255, 255, 255, 255), font=font_val)

        y_top1 = py1 - (tot / ymax) * (py1 - py0)
        draw.rectangle((bx0, y_top1, bx1, y_top0), fill=(*col_hist, 235), outline=(255, 255, 255, 255), width=2)
        if hist >= 1.8:
            vtxt = f"{hist:.1f}"
            vw, vh = _text_size(draw, vtxt, font_val)
            draw.text(((bx0 + bx1 - vw) / 2, (y_top1 + y_top0 - vh) / 2), vtxt, fill=(255, 255, 255, 255), font=font_val)

        top_txt = f"{tot:.1f}" if ep_m is None else f"{tot:.1f} (e{ep_m:.0f})"
        vw, vh = _text_size(draw, top_txt, font_val)
        draw.text((gx_center - vw / 2, max(py0 + 36, y_top1 - vh - 5)), top_txt, fill=(15, 23, 42, 255), font=font_val)

    lx = px0 + 18
    ly = py0 + 10
    for slbl, col in (("Live Triggered", col_live), ("History Audit", col_hist)):
        draw.rectangle((lx, ly + 4, lx + 18, ly + 22), fill=(*col, 235))
        draw.text((lx + 24, ly + 2), slbl, fill=(30, 41, 59, 255), font=font_val)
        sw, _ = _text_size(draw, slbl, font_val)
        lx += sw + 42
    draw.line((lx, ly + 13, lx + 22, ly + 13), fill=(220, 38, 38, 220), width=3)
    draw.text((lx + 28, ly + 2), f"Cap={max_budget:.0f}", fill=(185, 28, 28, 255), font=font_val)

    title = "Unified Query Budget Breakdown (OOD-PPL Budget)"
    tw, _ = _text_size(draw, title, font_title)
    draw.text(((px0 + px1 - tw) / 2, y0 + 12), title, fill=(15, 23, 42, 255), font=font_title)
    draw.text((x0 + 8, (py0 + py1) / 2 - 14), "Queries", fill=(51, 65, 85, 255), font=font_axis)
    note = "Labels above bars show mean total queries (e=mean query episode); hard cap q <= 20"
    nw, _ = _text_size(draw, note, font_val)
    draw.text(((px0 + px1 - nw) / 2, py1 + 48), note, fill=(71, 85, 105, 255), font=font_val)


def plot_multitask_main(summary_path: Path, out_png: Path, *, max_budget: float = 20.0) -> None:
    data = json.loads(summary_path.read_text())
    per_task = data["per_task"]
    overall = data["overall_across_tasks"]
    n_seeds = len(data["seeds"])

    W, H = 2200, 1480
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(34, bold=True)
    f_sub = _load_font(22)
    f_title = _load_font(24, bold=True)
    f_axis = _load_font(20, bold=True)
    f_tick = _load_font(18)
    f_leg = _load_font(20, bold=True)
    f_val = _load_font(14, bold=True)

    title = f"CoVeR 5-Task x {n_seeds}-Seed Closed-Loop Benchmark (Main Table 1)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 24), title, fill=(15, 23, 42, 255), font=f_head)
    sub = "Neutral lighting | Unified constant-rate dual budget (q <= 20) vs. CoVeR 3.0 & Raw VLM (*Stack Raw VLM = horizon shortcut)"
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 70), sub, fill=(71, 85, 105, 255), font=f_sub)

    leg_items = [(ARM_STYLE[a][0], ARM_STYLE[a][1], False) for a in ARMS if a in overall]
    _draw_legend_row(canvas, leg_items, 114, W, f_leg)

    pw, ph = 1020, 590
    gx, gy = 60, 180
    g_keys = [k for k, _ in TASK_LABELS] + ["__overall__"]
    g_lbls = [lbl for _, lbl in TASK_LABELS] + ["Overall"]

    def _vals_for(arm: str, metric: str, scale: float = 1.0, fmt: str = ".0f"):
        vals, lbls = [], []
        for tk in g_keys:
            d = overall.get(arm, {}) if tk == "__overall__" else per_task.get(tk, {}).get(arm, {})
            v = float(d.get(metric) or 0.0)
            vals.append(v)
            lbls.append(format(v * scale, fmt))
        return vals, lbls

    # Panel A: Held-out Task Success Rate
    s_task = []
    for arm in ARMS:
        vals, lbls = _vals_for(arm, "final_eval_rate_mean", scale=100.0, fmt=".0f")
        s_task.append((ARM_STYLE[arm][0], ARM_STYLE[arm][1], vals, lbls))
    _draw_grouped_bars(
        canvas,
        (gx, gy, gx + pw, gy + ph),
        title="Final Held-Out Task Success Rate (%)",
        ylabel="Task",
        groups=g_lbls,
        series=s_task,
        ylim=(0.0, 1.08),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note="Mean held-out success across 10 seeds per task (Overall = 50 runs)",
    )

    # Panel B: Judgment Accuracy (%)
    s_judge = []
    for arm in ARMS:
        vals, lbls = _vals_for(arm, "judge_acc_mean", scale=100.0, fmt=".0f")
        s_judge.append((ARM_STYLE[arm][0], ARM_STYLE[arm][1], vals, lbls))
    auto_b = overall.get("ood_ppl_fused_dyn_budget", {}).get("auto_judge_acc_mean")
    auto_note = (
        f"Autonomous (non-queried) judgment acc for OOD-PPL Budget: {auto_b * 100:.1f}%"
        if auto_b is not None
        else "Episode-level reward judgment accuracy (%)"
    )
    _draw_grouped_bars(
        canvas,
        (gx + pw + 40, gy, gx + 2 * pw + 40, gy + ph),
        title="Reward Judgment Accuracy (%)",
        ylabel="Acc",
        groups=g_lbls,
        series=s_judge,
        ylim=(0.0, 1.08),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note=auto_note,
    )

    # Panel C: Final Replay False Positives
    s_rfp = []
    max_rfp = 10.0
    for arm in ("raw_vlm", "cover_v3", "ood_ppl_fused_dyn_budget"):
        vals, lbls = _vals_for(arm, "final_replay_fp_mean", scale=1.0, fmt=".1f")
        max_rfp = max(max_rfp, max(vals))
        s_rfp.append((ARM_STYLE[arm][0], ARM_STYLE[arm][1], vals, lbls))
    _draw_grouped_bars(
        canvas,
        (gx, gy + ph + 40, gx + pw, gy + 2 * ph + 40),
        title="Final Replay False Positives (Lower = Better)",
        ylabel="FPs",
        groups=g_lbls,
        series=s_rfp,
        ylim=(0.0, max_rfp * 1.12),
        y_pct=False,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note="Oracle omitted (= 0.0 FPs across all tasks)",
    )

    # Panel D: Query budget composition
    _draw_stacked_queries(
        canvas,
        (gx + pw + 40, gy + ph + 40, gx + 2 * pw + 40, gy + 2 * ph + 40),
        summary=data,
        budget_arm="ood_ppl_fused_dyn_budget",
        max_budget=max_budget,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").resize((W // 2, H // 2), Image.Resampling.LANCZOS).save(out_png)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, default=RESULTS_DIR / "multitask_main_5x10", nargs="?")
    parser.add_argument("--max-budget", type=float, default=20.0)
    args = parser.parse_args()
    out_png = args.result_dir / "multitask_main_5x10.png"
    plot_multitask_main(args.result_dir / "sim_ppl_summary.json", out_png, max_budget=args.max_budget)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
