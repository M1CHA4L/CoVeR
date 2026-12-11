"""Render 2x2 PIL chart for the place_in_bin 6+0 vs. 2+4 confirmation budget-split ablation."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
RM_DIR = SCRIPT_DIR.parent / "rm_progression"
if str(RM_DIR) not in sys.path:
    sys.path.insert(0, str(RM_DIR))

from plot_rm_progression import _draw_panel, _load_font, _text_size  # noqa: E402
from cover.paths import RESULTS_DIR  # noqa: E402

ARM_META = {
    "b2_0": ("2+0 (Ref)", (148, 163, 184), True),
    "b6_0": ("6+0 (Pre-Train)", (234, 88, 12), True),
    "b2_4_nov": ("2+4 (P2 Novelty)", (37, 99, 235), False),
    "b2_4_pos_first": ("2+4 (P2 Pos-First)", (16, 185, 129), False),
}


def _draw_legend_row(canvas: Image.Image, items: list[tuple[str, tuple[int, int, int], bool]], y_top: int, width: int, font) -> None:
    draw = ImageDraw.Draw(canvas)
    item_widths = [_text_size(draw, lbl, font)[0] + 58 for lbl, _, _ in items]
    tot_w = sum(item_widths) + 28 * (len(items) - 1)
    cx = max(30, (width - tot_w) / 2)
    for (lbl, col, dashed), iw in zip(items, item_widths, strict=True):
        if dashed:
            draw.line((cx, y_top + 14, cx + 14, y_top + 14), fill=(col[0], col[1], col[2], 255), width=5)
            draw.line((cx + 20, y_top + 14, cx + 34, y_top + 14), fill=(col[0], col[1], col[2], 255), width=5)
        else:
            draw.line((cx, y_top + 14, cx + 34, y_top + 14), fill=(col[0], col[1], col[2], 255), width=6)
            draw.ellipse((cx + 12, y_top + 9, cx + 22, y_top + 19), fill=(col[0], col[1], col[2], 255), outline=(255, 255, 255, 255), width=2)
        draw.text((cx + 42, y_top + 1), lbl, fill=(30, 41, 59, 255), font=font)
        cx += iw + 28


def _draw_grouped_bars(
    canvas: Image.Image,
    rect: tuple[int, int, int, int],
    *,
    title: str,
    ylabel: str,
    groups: list[str],
    series: list[tuple[str, tuple[int, int, int], list[float], list[str] | None]],
    ylim: tuple[float, float],
    y_pct: bool,
    font_title,
    font_axis,
    font_tick,
    font_val,
    sub_note: str | None = None,
) -> None:
    x0, y0, x1, y1 = rect
    pad_l, pad_r, pad_t, pad_b = 132, 32, 62, 86
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((px0, py0, px1, py1), fill=(252, 253, 255, 255), outline=(203, 213, 225, 255), width=2)

    ymin, ymax = ylim
    for k in range(5):
        yv = ymin + k / 4.0 * (ymax - ymin)
        yp = py1 - (yv - ymin) / max(1e-9, ymax - ymin) * (py1 - py0)
        draw.line((px0, yp, px1, yp), fill=(226, 232, 240, 255), width=1)
        lbl = f"{yv * 100:.0f}%" if y_pct else f"{yv:.1f}"
        tw, th = _text_size(draw, lbl, font_tick)
        draw.text((px0 - tw - 12, yp - th / 2), lbl, fill=(71, 85, 105, 255), font=font_tick)

    n_g = len(groups)
    n_s = len(series)
    group_w = (px1 - px0) / max(1, n_g)
    bar_w = min(46.0, group_w * 0.72 / max(1, n_s))
    gap = 4.0

    for gi, g_lbl in enumerate(groups):
        gx_center = px0 + (gi + 0.5) * group_w
        tot_bw = n_s * bar_w + (n_s - 1) * gap
        bx_start = gx_center - tot_bw / 2.0
        for si, (_, col, vals, extra_lbls) in enumerate(series):
            val = float(vals[gi])
            bx0 = bx_start + si * (bar_w + gap)
            bx1 = bx0 + bar_w
            by = py1 - (min(ymax, max(ymin, val)) - ymin) / max(1e-9, ymax - ymin) * (py1 - py0)
            draw.rectangle((bx0, by, bx1, py1), fill=(col[0], col[1], col[2], 235), outline=(255, 255, 255, 255), width=1)
            vtxt = extra_lbls[gi] if extra_lbls is not None else (f"{val * 100:.0f}" if y_pct else f"{val:.1f}")
            vw, vh = _text_size(draw, vtxt, font_val)
            draw.text(((bx0 + bx1 - vw) / 2, max(py0 + 2, by - vh - 4)), vtxt, fill=(30, 41, 59, 255), font=font_val)
        gw, _ = _text_size(draw, g_lbl, font_tick)
        draw.text((gx_center - gw / 2, py1 + 12), g_lbl, fill=(51, 65, 85, 255), font=font_tick)

    tw, _ = _text_size(draw, title, font_title)
    draw.text(((px0 + px1 - tw) / 2, y0 + 12), title, fill=(15, 23, 42, 255), font=font_title)
    draw.text((x0 + 8, (py0 + py1) / 2 - 14), ylabel, fill=(51, 65, 85, 255), font=font_axis)
    if sub_note:
        nw, _ = _text_size(draw, sub_note, font_val)
        draw.text(((px0 + px1 - nw) / 2, py1 + 48), sub_note, fill=(71, 85, 105, 255), font=font_val)


def _draw_stacked_extra4(
    canvas: Image.Image,
    rect: tuple[int, int, int, int],
    *,
    agg: dict,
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

    ymax = 5.2
    for k in range(5):
        yv = k
        yp = py1 - (yv / ymax) * (py1 - py0)
        draw.line((px0, yp, px1, yp), fill=(226, 232, 240, 255), width=1)
        lbl = f"{yv:.0f}"
        tw, th = _text_size(draw, lbl, font_tick)
        draw.text((px0 - tw - 12, yp - th / 2), lbl, fill=(71, 85, 105, 255), font=font_tick)

    target_arms = [("b6_0", "6+0 (Pre)"), ("b2_4_nov", "2+4 (Nov)"), ("b2_4_pos_first", "2+4 (Pos1st)")]
    segs = [
        ("extra4_head_fp_caught_mean", "Head FP Caught", (220, 38, 38)),
        ("extra4_head_fn_caught_mean", "Head FN Caught", (245, 158, 11)),
        ("extra4_already_correct_mean", "Already Correct", (148, 163, 184)),
    ]
    n_g = len(target_arms)
    group_w = (px1 - px0) / n_g
    bar_w = min(115.0, group_w * 0.45)

    for gi, (arm, glbl) in enumerate(target_arms):
        d = agg[arm]
        gx_center = px0 + (gi + 0.5) * group_w
        bx0, bx1 = gx_center - bar_w / 2, gx_center + bar_w / 2
        cur_y = 0.0
        for key, _, col in segs:
            val = float(d.get(key) or 0.0)
            y_bot = py1 - (cur_y / ymax) * (py1 - py0)
            y_top = py1 - ((cur_y + val) / ymax) * (py1 - py0)
            draw.rectangle((bx0, y_top, bx1, y_bot), fill=(col[0], col[1], col[2], 235), outline=(255, 255, 255, 255), width=2)
            if val >= 0.35:
                vtxt = f"{val:.1f}"
                vw, vh = _text_size(draw, vtxt, font_val)
                draw.text(((bx0 + bx1 - vw) / 2, (y_top + y_bot - vh) / 2), vtxt, fill=(255, 255, 255, 255), font=font_val)
            cur_y += val

        tot_err = float(d.get("extra4_head_error_hits_mean") or 0.0)
        nov_m = float(d.get("extra4_mean_novelty_mean") or 0.0)
        top_txt = f"Err {tot_err:.1f}/4 (nov={nov_m:.3f})"
        vw, vh = _text_size(draw, top_txt, font_val)
        y_top_bar = py1 - (cur_y / ymax) * (py1 - py0)
        draw.text((gx_center - vw / 2, max(py0 + 4, y_top_bar - vh - 6)), top_txt, fill=(15, 23, 42, 255), font=font_val)

        gw, _ = _text_size(draw, glbl, font_tick)
        draw.text((gx_center - gw / 2, py1 + 12), glbl, fill=(51, 65, 85, 255), font=font_tick)

    # Inline legend inside top-right of Panel D
    lx = px0 + 18
    ly = py0 + 14
    for _, slbl, col in segs:
        draw.rectangle((lx, ly + 4, lx + 18, ly + 22), fill=(col[0], col[1], col[2], 235))
        draw.text((lx + 24, ly + 2), slbl, fill=(30, 41, 59, 255), font=font_val)
        sw, _ = _text_size(draw, slbl, font_val)
        lx += sw + 44

    title = "Value of Extra 4 Confirmations (#3..#6)"
    tw, _ = _text_size(draw, title, font_title)
    draw.text(((px0 + px1 - tw) / 2, y0 + 12), title, fill=(15, 23, 42, 255), font=font_title)
    draw.text((x0 + 8, (py0 + py1) / 2 - 14), "Count / 4", fill=(51, 65, 85, 255), font=font_axis)
    note = "Breakdown vs. current online head prediction just before each confirmation"
    nw, _ = _text_size(draw, note, font_val)
    draw.text(((px0 + px1 - nw) / 2, py1 + 48), note, fill=(71, 85, 105, 255), font=font_val)


def plot_phase2_split(summary_path: Path, out_png: Path) -> None:
    data = json.loads(summary_path.read_text())
    agg = data["aggregate"]
    arms = data["arms"]
    n_seeds = len(data["seeds"])
    p2_cps = [int(data["poison_episodes"]) + int(c) for c in data.get("p2_checkpoints", (9, 18, 27, 36))]

    W, H = 2200, 1480
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(34, bold=True)
    f_sub = _load_font(22)
    f_title = _load_font(24, bold=True)
    f_axis = _load_font(20, bold=True)
    f_tick = _load_font(18)
    f_leg = _load_font(20, bold=True)
    f_val = _load_font(16, bold=True)

    title = f"place_in_bin Budget Split: 6+0 vs. 2+4 Closed-Loop Confirmation ({n_seeds} Seeds)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 24), title, fill=(15, 23, 42, 255), font=f_head)
    sub = "Shared Phase-1 checkpoint & identical first 2 confirms | Remaining 4: before Phase 2 (6+0) vs. paced during Phase 2 (2+4)"
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 70), sub, fill=(71, 85, 105, 255), font=f_sub)

    leg_items = [(ARM_META[a][0], ARM_META[a][1], ARM_META[a][2]) for a in arms if a in agg]
    _draw_legend_row(canvas, leg_items, 114, W, f_leg)

    pw, ph = 1020, 590
    gx, gy = 60, 180

    # Panel A: Held-Out Policy Recovery Curves with vertical checkpoint markers
    s_curves = []
    for arm in arms:
        if arm not in agg:
            continue
        _, col, dashed = ARM_META[arm]
        ec = agg[arm]["eval_curve"]
        s_curves.append({
            "x": [float(pt["episode"]) for pt in ec],
            "y": [float(pt["eval_rate_mean"]) for pt in ec],
            "std": None if dashed else [float(pt["eval_rate_std"]) for pt in ec],
            "color": col,
            "dashed": dashed,
        })

    _draw_panel(
        canvas,
        (gx, gy, gx + pw, gy + ph),
        title="Held-Out Policy Recovery Curves (ep=25..70)",
        xlabel="Episode (P2 Confirms @ ep=34, 43, 52, 61)",
        ylabel="Task",
        xlim=(25.0, 70.0),
        ylim=(0.0, 1.02),
        series=s_curves,
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
    )
    # Subtle vertical dashed markers inside Panel A plot box
    px0, py0, px1, py1 = gx + 132, gy + 58, gx + pw - 32, gy + ph - 76
    for cp_ep in p2_cps:
        xp = px0 + (cp_ep - 25.0) / 45.0 * (px1 - px0)
        y_pos = py0 + 4.0
        while y_pos < py1 - 4.0:
            draw.line((xp, y_pos, xp, min(py1 - 2.0, y_pos + 10.0)), fill=(100, 116, 139, 130), width=2)
            y_pos += 18.0

    # Panel B: Late-Stage Sustained Recovery Bars
    b_groups = ["Last-3", "Last-5", "Stable 7/9", "Stable 8/9", "Post-7 Mean"]
    b_keys = ["last3_eval_rate_mean", "last5_eval_rate_mean", "solved_stable_7of9_mean", "solved_stable_8of9_mean", "post_first7_mean_eval_rate_mean"]
    b_series = [
        (ARM_META[a][0], ARM_META[a][1], [float(agg[a].get(k) or 0.0) for k in b_keys], None)
        for a in arms
        if a in agg
    ]
    _draw_grouped_bars(
        canvas,
        (gx + pw + 40, gy, gx + 2 * pw + 40, gy + ph),
        title="Sustained Recovery & Stability Metrics (%)",
        ylabel="Rate",
        groups=b_groups,
        series=b_series,
        ylim=(0.0, 1.02),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note="Bar values shown in percent",
    )

    # Panel C: Reward Recall, Final Probe Acc, and New/Replay FP counts annotated clearly
    c_groups = ["New TP Rec", "Replay TP Rec", "Probe Acc", "New FP (cnt)", "Replay FP (cnt)"]
    max_fp = max(
        max(float(agg[a].get("new_issued_fp_mean") or 0.0), float(agg[a].get("final_replay_fp_mean") or 0.0))
        for a in arms
        if a in agg
    )
    fp_norm = max(max_fp * 1.15, 6.0)
    c_series = []
    for a in arms:
        if a not in agg:
            continue
        d = agg[a]
        nfp = float(d.get("new_issued_fp_mean") or 0.0)
        rfp = float(d.get("final_replay_fp_mean") or 0.0)
        vals = [
            float(d.get("new_tp_recall_mean") or 0.0),
            float(d.get("final_replay_tp_recall_mean") or 0.0),
            float(d.get("final_probe_acc_mean") or 0.0),
            nfp / fp_norm,
            rfp / fp_norm,
        ]
        lbls = [
            f"{vals[0] * 100:.0f}%",
            f"{vals[1] * 100:.0f}%",
            f"{vals[2] * 100:.0f}%",
            f"{nfp:.1f}",
            f"{rfp:.1f}",
        ]
        c_series.append((ARM_META[a][0], ARM_META[a][1], vals, lbls))

    _draw_grouped_bars(
        canvas,
        (gx, gy + ph + 40, gx + pw, gy + 2 * ph + 40),
        title="Reward Recall, Probe Accuracy & False Positives",
        ylabel="Norm",
        groups=c_groups,
        series=c_series,
        ylim=(0.0, 1.08),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note=f"Left 3 groups: % | Right 2 groups: mean FP count (axis top = {fp_norm:.1f} FPs)",
    )

    # Panel D: Value of Extra 4 Confirmations (#3..#6)
    _draw_stacked_extra4(
        canvas,
        (gx + pw + 40, gy + ph + 40, gx + 2 * pw + 40, gy + 2 * ph + 40),
        agg=agg,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").resize((W // 2, H // 2), Image.Resampling.LANCZOS).save(out_png)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, default=RESULTS_DIR / "place_in_bin_phase2_split", nargs="?")
    args = parser.parse_args()
    out_png = args.result_dir / "place_in_bin_phase2_split.png"
    plot_phase2_split(args.result_dir / "summary.json", out_png)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
