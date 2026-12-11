"""Render 2x2 PIL chart for the place_in_bin 2+4 two-stage flip-likely selection ablation."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
RM_DIR = SCRIPT_DIR.parent / "rm_progression"
for d in (SCRIPT_DIR, RM_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from plot_phase2_budget_split import _draw_grouped_bars, _draw_legend_row  # noqa: E402
from plot_rm_progression import _draw_panel, _load_font, _text_size  # noqa: E402
from cover.paths import RESULTS_DIR  # noqa: E402

ARM_META = {
    "b2_0": ("2+0 (Ref)", (148, 163, 184), True),
    "b6_0": ("6+0 (Pre-Ref)", (100, 116, 139), True),
    "b2_4_pos_first": ("2+4 Pos-First", (234, 88, 12), True),
    "b2_4_fn_first": ("2+4 FN-First", (139, 92, 246), False),
    "b2_4_flip_alt": ("2+4 Flip-Alt", (37, 99, 235), False),
    "b2_4_flip_critic": ("2+4 Flip-Critic", (16, 185, 129), False),
}


def _draw_stacked_flip_extra4(
    canvas: Image.Image,
    rect: tuple[int, int, int, int],
    *,
    agg: dict,
    arms: list[str],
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

    target_arms = [(a, ARM_META[a][0].replace("2+4 ", "")) for a in arms if a in agg]
    segs = [
        ("extra4_head_fp_caught_mean", "Head FP Caught", (220, 38, 38)),
        ("extra4_head_fn_caught_mean", "Head FN Caught", (245, 158, 11)),
        ("extra4_already_correct_mean", "Already Correct", (148, 163, 184)),
    ]
    n_g = len(target_arms)
    group_w = (px1 - px0) / max(1, n_g)
    bar_w = min(98.0, group_w * 0.52)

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
            if val >= 0.30:
                vtxt = f"{val:.1f}"
                vw, vh = _text_size(draw, vtxt, font_val)
                draw.text(((bx0 + bx1 - vw) / 2, (y_top + y_bot - vh) / 2), vtxt, fill=(255, 255, 255, 255), font=font_val)
            cur_y += val

        tot_err = float(d.get("extra4_head_error_hits_mean") or 0.0)
        res_tp = float(d.get("p2_restored_tp_mean") or 0.0)
        top_txt = f"Err {tot_err:.1f}/4 (res={res_tp:.1f})"
        vw, vh = _text_size(draw, top_txt, font_val)
        y_top_bar = py1 - (cur_y / ymax) * (py1 - py0)
        draw.text((gx_center - vw / 2, max(py0 + 38, y_top_bar - vh - 6)), top_txt, fill=(15, 23, 42, 255), font=font_val)

        gw, _ = _text_size(draw, glbl, font_tick)
        draw.text((gx_center - gw / 2, py1 + 12), glbl, fill=(51, 65, 85, 255), font=font_tick)

    lx = px0 + 18
    ly = py0 + 10
    for _, slbl, col in segs:
        draw.rectangle((lx, ly + 4, lx + 18, ly + 22), fill=(col[0], col[1], col[2], 235))
        draw.text((lx + 24, ly + 2), slbl, fill=(30, 41, 59, 255), font=font_val)
        sw, _ = _text_size(draw, slbl, font_val)
        lx += sw + 44

    title = "Value of 4 Phase-2 Confirmations (#3..#6)"
    tw, _ = _text_size(draw, title, font_title)
    draw.text(((px0 + px1 - tw) / 2, y0 + 12), title, fill=(15, 23, 42, 255), font=font_title)
    draw.text((x0 + 8, (py0 + py1) / 2 - 14), "Count / 4", fill=(51, 65, 85, 255), font=font_axis)
    note = "Breakdown vs. current online head prediction just before each Phase-2 confirmation"
    nw, _ = _text_size(draw, note, font_val)
    draw.text(((px0 + px1 - nw) / 2, py1 + 48), note, fill=(71, 85, 105, 255), font=font_val)


def plot_phase2_flip(summary_path: Path, out_png: Path, ref_summary: Path | None = None) -> None:
    data = json.loads(summary_path.read_text())
    agg = dict(data["aggregate"])
    flip_arms = list(data["arms"])
    n_seeds = len(data["seeds"])
    p2_cps = [int(data["poison_episodes"]) + int(c) for c in data.get("p2_checkpoints", (9, 18, 27, 36))]

    display_arms = list(flip_arms)
    if ref_summary is not None and ref_summary.is_file():
        ref_data = json.loads(ref_summary.read_text())
        if ref_data.get("seeds") == data.get("seeds"):
            ref_agg = ref_data.get("aggregate", {})
            for ref_arm in ("b2_0", "b6_0"):
                if ref_arm in ref_agg and ref_arm not in agg:
                    agg[ref_arm] = ref_agg[ref_arm]
                    display_arms.insert(0 if ref_arm == "b2_0" else 1, ref_arm)

    W, H = 2200, 1480
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(34, bold=True)
    f_sub = _load_font(22)
    f_title = _load_font(24, bold=True)
    f_axis = _load_font(20, bold=True)
    f_tick = _load_font(18)
    f_leg = _load_font(19, bold=True)
    f_val = _load_font(15, bold=True)

    title = f"place_in_bin 2+4 Two-Stage Flip-Likely Selection vs. Pos-First ({n_seeds} Seeds)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 24), title, fill=(15, 23, 42, 255), font=f_head)
    sub = "Shared Phase-1 checkpoint & identical first 2 confirms | Fixed 2+4 schedule (ep=34, 43, 52, 61) | Flip-likely filter -> visual novelty"
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 70), sub, fill=(71, 85, 105, 255), font=f_sub)

    leg_items = [(ARM_META[a][0], ARM_META[a][1], ARM_META[a][2]) for a in display_arms if a in agg]
    _draw_legend_row(canvas, leg_items, 114, W, f_leg)

    pw, ph = 1020, 590
    gx, gy = 60, 180

    # Panel A: Held-Out Policy Recovery Curves
    s_curves = []
    for arm in display_arms:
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
    px0, py0, px1, py1 = gx + 132, gy + 58, gx + pw - 32, gy + ph - 76
    for cp_ep in p2_cps:
        xp = px0 + (cp_ep - 25.0) / 45.0 * (px1 - px0)
        y_pos = py0 + 4.0
        while y_pos < py1 - 4.0:
            draw.line((xp, y_pos, xp, min(py1 - 2.0, y_pos + 10.0)), fill=(100, 116, 139, 130), width=2)
            y_pos += 18.0

    # Panel B: Sustained Recovery & Stability (paired 2+4 arms + optional refs)
    bar_arms = [a for a in display_arms if a in agg]
    b_groups = ["Last-3", "Last-5", "Stable 7/9", "Stable 8/9", "Post-7 Mean"]
    b_keys = ["last3_eval_rate_mean", "last5_eval_rate_mean", "solved_stable_7of9_mean", "solved_stable_8of9_mean", "post_first7_mean_eval_rate_mean"]
    b_series = [
        (ARM_META[a][0], ARM_META[a][1], [float(agg[a].get(k) or 0.0) for k in b_keys], None)
        for a in bar_arms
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

    # Panel C: True Success Recall vs False Positives
    c_groups = ["New TP Rec", "Late36 TP Rec", "Replay TP Rec", "New FP (cnt)", "Replay FP (cnt)"]
    max_fp = max(
        max(float(agg[a].get("new_issued_fp_mean") or 0.0), float(agg[a].get("final_replay_fp_mean") or 0.0))
        for a in bar_arms
    )
    fp_norm = max(max_fp * 1.15, 6.0)
    c_series = []
    for a in bar_arms:
        d = agg[a]
        nfp = float(d.get("new_issued_fp_mean") or 0.0)
        rfp = float(d.get("final_replay_fp_mean") or 0.0)
        vals = [
            float(d.get("new_tp_recall_mean") or 0.0),
            float(d.get("late36_tp_recall_mean") or 0.0),
            float(d.get("final_replay_tp_recall_mean") or 0.0),
            nfp / fp_norm,
            rfp / fp_norm,
        ]
        lbls = [
            f"{vals[0] * 100:.0f}",
            f"{vals[1] * 100:.0f}",
            f"{vals[2] * 100:.0f}",
            f"{nfp:.1f}",
            f"{rfp:.1f}",
        ]
        c_series.append((ARM_META[a][0], ARM_META[a][1], vals, lbls))

    _draw_grouped_bars(
        canvas,
        (gx, gy + ph + 40, gx + pw, gy + 2 * ph + 40),
        title="True Success Recall (%) vs. False Positives (cnt)",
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

    # Panel D: Value of the 4 Phase-2 Confirmations (paired 2+4 arms)
    _draw_stacked_flip_extra4(
        canvas,
        (gx + pw + 40, gy + ph + 40, gx + 2 * pw + 40, gy + 2 * ph + 40),
        agg=agg,
        arms=flip_arms,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").resize((W // 2, H // 2), Image.Resampling.LANCZOS).save(out_png)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, default=RESULTS_DIR / "place_in_bin_flip_select", nargs="?")
    parser.add_argument("--ref-summary", type=Path, default=RESULTS_DIR / "place_in_bin_phase2_split" / "summary.json")
    args = parser.parse_args()
    out_png = args.result_dir / "place_in_bin_flip_select.png"
    plot_phase2_flip(args.result_dir / "summary.json", out_png, ref_summary=args.ref_summary)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
