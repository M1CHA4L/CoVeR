"""Render publication-quality reward-model progression plots using PIL (2x supersampled)."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cover.paths import RESULTS_DIR

PALETTE = {
    "raw_vlm": (148, 163, 184),
    "cover_v3": (37, 99, 235),
    "cover_v3_active": (37, 99, 235),
    "cover_v3_preserve": (16, 185, 129),
    "ood_ppl_fused_dyn": (234, 88, 12),
    "cover_v3_passive": (139, 92, 246),
    "cover_v3_preserve_passive": (217, 70, 239),
}

LABELS = {
    "raw_vlm": "Raw VLM (static)",
    "cover_v3": "CoVeR 3.0 (q=20)",
    "cover_v3_active": "CoVeR 3.0 Active (q=16)",
    "cover_v3_preserve": "CoVeR 3.0 Preserve (q=20)",
    "ood_ppl_fused_dyn": "OOD-PPL Fused Dyn",
    "cover_v3_passive": "CoVeR 3.0 Passive Logs",
    "cover_v3_preserve_passive": "CoVeR Preserve Passive",
}


def _load_font(size: int, *, bold: bool = False):
    candidates = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    )
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, txt: str, font) -> tuple[int, int]:
    box = draw.textbbox((0, 0), txt, font=font)
    return box[2] - box[0], box[3] - box[1]


def _draw_panel(
    canvas: Image.Image,
    rect: tuple[int, int, int, int],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    series: list[dict],
    y_pct: bool = False,
    font_title,
    font_axis,
    font_tick,
):
    """Draw one anti-aliased chart panel with grid, ±std bands, curves, and markers."""
    x0, y0, x1, y1 = rect
    pad_l, pad_r, pad_t, pad_b = 132, 32, 58, 76
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((px0, py0, px1, py1), fill=(252, 253, 255, 255), outline=(203, 213, 225, 255), width=2)

    xmin, xmax = xlim
    ymin, ymax = ylim
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0

    def tx(v: float) -> float:
        return px0 + (v - xmin) / (xmax - xmin) * (px1 - px0)

    def ty(v: float) -> float:
        return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

    # Grid lines and tick labels
    for k in range(5):
        frac = k / 4.0
        yv = ymin + frac * (ymax - ymin)
        yp = ty(yv)
        draw.line((px0, yp, px1, yp), fill=(226, 232, 240, 255), width=1)
        lbl = f"{yv * 100:.0f}%" if y_pct else f"{yv:.2f}"
        tw, th = _text_size(draw, lbl, font_tick)
        draw.text((px0 - tw - 12, yp - th / 2), lbl, fill=(71, 85, 105, 255), font=font_tick)

        xv = xmin + frac * (xmax - xmin)
        xp = tx(xv)
        draw.line((xp, py0, xp, py1), fill=(241, 245, 249, 255), width=1)
        xlbl = f"{xv:.0f}%" if xmax == 100.0 and xmin == 0.0 else (f"{xv:.0f}" if xmax >= 10 else f"{xv:.1f}")
        tw, th = _text_size(draw, xlbl, font_tick)
        draw.text((xp - tw / 2, py1 + 10), xlbl, fill=(71, 85, 105, 255), font=font_tick)

    # Shaded std bands first
    for s in series:
        xs, ys, stds, col = s["x"], s["y"], s.get("std"), s["color"]
        if len(xs) < 2 or stds is None:
            continue
        upper = [(tx(x), ty(min(ymax, max(ymin, y + sd)))) for x, y, sd in zip(xs, ys, stds, strict=True)]
        lower = [(tx(x), ty(min(ymax, max(ymin, y - sd)))) for x, y, sd in reversed(list(zip(xs, ys, stds, strict=True)))]
        odraw.polygon(upper + lower, fill=(col[0], col[1], col[2], 32))

    canvas.alpha_composite(overlay)
    draw = ImageDraw.Draw(canvas)

    # Curves and markers
    for s in series:
        xs, ys, col = s["x"], s["y"], s["color"]
        dashed = bool(s.get("dashed", False))
        if len(xs) == 0:
            continue
        pts = [(tx(x), ty(min(ymax, max(ymin, y)))) for x, y in zip(xs, ys, strict=True)]
        if len(pts) >= 2:
            if not dashed:
                draw.line(pts, fill=(col[0], col[1], col[2], 255), width=5, joint="curve")
            else:
                dash_len, gap_len = 18.0, 12.0
                for i in range(len(pts) - 1):
                    x_a, y_a = pts[i]
                    x_b, y_b = pts[i + 1]
                    dx, dy = x_b - x_a, y_b - y_a
                    seg_len = (dx * dx + dy * dy) ** 0.5
                    if seg_len <= 1e-6:
                        continue
                    pos = 0.0
                    while pos < seg_len:
                        end = min(seg_len, pos + dash_len)
                        t0, t1 = pos / seg_len, end / seg_len
                        draw.line(
                            (x_a + dx * t0, y_a + dy * t0, x_a + dx * t1, y_a + dy * t1),
                            fill=(col[0], col[1], col[2], 230),
                            width=4,
                        )
                        pos += dash_len + gap_len
        if not dashed:
            step_m = max(1, len(pts) // 8)
            for idx_p in range(0, len(pts), step_m):
                mx, my = pts[idx_p]
                draw.ellipse((mx - 5, my - 5, mx + 5, my + 5), fill=(col[0], col[1], col[2], 255), outline=(255, 255, 255, 255), width=2)
            mx, my = pts[-1]
            draw.ellipse((mx - 6, my - 6, mx + 6, my + 6), fill=(col[0], col[1], col[2], 255), outline=(255, 255, 255, 255), width=2)

    # Panel title and axis labels
    tw, th = _text_size(draw, title, font_title)
    draw.text(((px0 + px1 - tw) / 2, y0 + 12), title, fill=(15, 23, 42, 255), font=font_title)
    xw, _ = _text_size(draw, xlabel, font_axis)
    draw.text(((px0 + px1 - xw) / 2, py1 + 40), xlabel, fill=(51, 65, 85, 255), font=font_axis)
    draw.text((x0 + 8, (py0 + py1) / 2 - 14), ylabel, fill=(51, 65, 85, 255), font=font_axis)


def _draw_legend(canvas: Image.Image, arms: list[str], y_top: int, width: int, font) -> None:
    draw = ImageDraw.Draw(canvas)
    items = [(LABELS.get(a, a), PALETTE[a]) for a in arms]
    item_widths = [_text_size(draw, lbl, font)[0] + 54 for lbl, _ in items]
    tot_w = sum(item_widths) + 28 * (len(items) - 1)
    cx = max(40, (width - tot_w) / 2)
    for (lbl, col), iw in zip(items, item_widths, strict=True):
        draw.line((cx, y_top + 14, cx + 34, y_top + 14), fill=(col[0], col[1], col[2], 255), width=6)
        draw.ellipse((cx + 12, y_top + 9, cx + 22, y_top + 19), fill=(col[0], col[1], col[2], 255), outline=(255, 255, 255, 255), width=2)
        draw.text((cx + 42, y_top + 1), lbl, fill=(30, 41, 59, 255), font=font)
        cx += iw + 28


def plot_offline(summary_path: Path, out_png: Path) -> None:
    data = json.loads(summary_path.read_text())
    curves = data["curves"]["dinov2"]
    arms = data["arms"]

    W, H = 2200, 1480  # 2x supersampled -> 1100x740 final
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(36, bold=True)
    f_sub = _load_font(23)
    f_title = _load_font(26, bold=True)
    f_axis = _load_font(21, bold=True)
    f_tick = _load_font(19)
    f_leg = _load_font(22, bold=True)

    title = "Offline Real-World Reward-Model Progression (13 RoboRewardBench Tasks x 10 Seeds, DINOv2)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 26), title, fill=(15, 23, 42, 255), font=f_head)
    sub = "Pure autonomous reward-model evaluation on fixed held-out videos across stream progress (0% -> 100%, shaded = +-1 std)"
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 74), sub, fill=(71, 85, 105, 255), font=f_sub)
    _draw_legend(canvas, arms, 118, W, f_leg)

    panels = [
        ("holdout_acc", "Held-Out Accuracy", "Acc", (0.50, 1.00), True),
        ("holdout_f1", "Held-Out F1 Score", "F1", (0.45, 0.95), False),
        ("holdout_fp_rate", "Held-Out False-Positive Rate (Lower = Better)", "FPR", (0.00, 0.65), True),
        ("holdout_auroc", "Held-Out Ranking AUROC", "AUROC", (0.65, 1.00), False),
    ]
    pw, ph = 1020, 590
    gx, gy = 60, 180
    for idx, (metric, ptitle, ylbl, ylim, y_pct) in enumerate(panels):
        r, c = divmod(idx, 2)
        x0 = gx + c * (pw + 40)
        y0 = gy + r * (ph + 40)
        series = []
        for arm in arms:
            pts = curves[arm]
            xs, ys, sds = [], [], []
            for pt in pts:
                val = pt.get(f"{metric}_mean")
                if val is not None:
                    xs.append(pt["progress"] * 100.0)
                    ys.append(val)
                    sds.append(pt.get(f"{metric}_std") or 0.0)
            series.append({"x": xs, "y": ys, "std": sds, "color": PALETTE[arm]})
        _draw_panel(
            canvas,
            (x0, y0, x0 + pw, y0 + ph),
            title=ptitle,
            xlabel="Stream Progress (%)",
            ylabel=ylbl,
            xlim=(0.0, 100.0),
            ylim=ylim,
            series=series,
            y_pct=y_pct,
            font_title=f_title,
            font_axis=f_axis,
            font_tick=f_tick,
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").resize((W // 2, H // 2), Image.Resampling.LANCZOS).save(out_png)


def plot_sim(summary_path: Path, out_png: Path) -> None:
    data = json.loads(summary_path.read_text())
    tasks = data["tasks"]
    arms = data["arms"]
    per_task = data["per_task"]

    W, H = 2600, 1980  # 2x supersampled -> 1300x990 final
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(36, bold=True)
    f_sub = _load_font(23)
    f_title = _load_font(24, bold=True)
    f_axis = _load_font(20, bold=True)
    f_tick = _load_font(18)
    f_leg = _load_font(22, bold=True)

    title = "Closed-Loop MuJoCo Reward-Model Progression Over Training Time (Unified Oracle Early-Stop, 5 Seeds)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 26), title, fill=(15, 23, 42, 255), font=f_head)
    sub = "Fixed 40-clip balanced probe accuracy & AUROC (zero-drift) + replay false-positive rate vs. training wall-clock time"
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 74), sub, fill=(71, 85, 105, 255), font=f_sub)
    _draw_legend(canvas, arms, 118, W, f_leg)

    pw, ph = 810, 540
    gx, gy = 45, 185
    for r, task in enumerate(tasks):
        tdict = per_task[task]
        max_t = max(
            max(pt["train_wall_s_mean"] or 0.0 for pt in tdict[a]["curve"])
            for a in arms
            if a in tdict
        )
        max_ep = max(pt["ep"] for pt in tdict[arms[0]]["curve"])

        # Col 0: Probe Accuracy vs. Training Time (s)
        s_acc = []
        # Col 1: Probe AUROC (solid) & F1 (dashed) vs. Episode
        s_auc = []
        # Col 2: Replay FP Rate vs. Training Time (s)
        s_rfp = []
        q_notes = []
        for arm in arms:
            curve = tdict[arm]["curve"]
            col = PALETTE[arm]
            xs_t, ys_acc, sd_acc = [], [], []
            xs_ep, ys_auc, sd_auc, xs_f1, ys_f1 = [], [], [], [], []
            xs_rt, ys_rfp, sd_rfp = [], [], []
            for pt in curve:
                t_val = pt.get("train_wall_s_mean")
                if t_val is not None and pt.get("probe_acc_mean") is not None:
                    xs_t.append(t_val)
                    ys_acc.append(pt["probe_acc_mean"])
                    sd_acc.append(pt.get("probe_acc_std") or 0.0)
                if pt.get("probe_auroc_mean") is not None:
                    xs_ep.append(float(pt["ep"]))
                    ys_auc.append(pt["probe_auroc_mean"])
                    sd_auc.append(pt.get("probe_auroc_std") or 0.0)
                if pt.get("probe_f1_mean") is not None:
                    xs_f1.append(float(pt["ep"]))
                    ys_f1.append(pt["probe_f1_mean"])
                if t_val is not None and pt.get("replay_fp_rate_mean") is not None:
                    xs_rt.append(t_val)
                    ys_rfp.append(pt["replay_fp_rate_mean"])
                    sd_rfp.append(pt.get("replay_fp_rate_std") or 0.0)
            s_acc.append({"x": xs_t, "y": ys_acc, "std": sd_acc, "color": col})
            s_auc.append({"x": xs_ep, "y": ys_auc, "std": sd_auc, "color": col})
            s_auc.append({"x": xs_f1, "y": ys_f1, "std": None, "color": col, "dashed": True})
            s_rfp.append({"x": xs_rt, "y": ys_rfp, "std": sd_rfp, "color": col})
            if tdict[arm].get("queries_mean", 0.0) > 0:
                short = {"cover_v3": "C3", "cover_v3_preserve": "CP", "ood_ppl_fused_dyn": "OP"}.get(arm, arm)
                q_notes.append(f"{short}:q={tdict[arm]['queries_mean']:.1f}")

        y0 = gy + r * (ph + 48)
        _draw_panel(
            canvas,
            (gx, y0, gx + pw, y0 + ph),
            title=f"{task} — Balanced Probe Accuracy vs. Time",
            xlabel="Training Time (s)",
            ylabel="Acc",
            xlim=(0.0, max_t),
            ylim=(0.35, 1.00),
            series=s_acc,
            y_pct=True,
            font_title=f_title,
            font_axis=f_axis,
            font_tick=f_tick,
        )
        _draw_panel(
            canvas,
            (gx + pw + 35, y0, gx + 2 * pw + 35, y0 + ph),
            title=f"{task} — Probe AUROC (solid) & F1 (dashed)",
            xlabel="Episode",
            ylabel="Score",
            xlim=(0.0, float(max_ep)),
            ylim=(0.35, 1.02),
            series=s_auc,
            y_pct=False,
            font_title=f_title,
            font_axis=f_axis,
            font_tick=f_tick,
        )
        op_q = tdict.get("ood_ppl_fused_dyn", {}).get("queries_mean", 0.0)
        _draw_panel(
            canvas,
            (gx + 2 * (pw + 35), y0, gx + 3 * pw + 70, y0 + ph),
            title=f"{task} — Replay FPR (q: 20 / 20 / {op_q:.1f})",
            xlabel="Training Time (s)",
            ylabel="FPR",
            xlim=(0.0, max_t),
            ylim=(0.0, 1.00),
            series=s_rfp,
            y_pct=True,
            font_title=f_title,
            font_axis=f_axis,
            font_tick=f_tick,
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").resize((W // 2, H // 2), Image.Resampling.LANCZOS).save(out_png)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, default=RESULTS_DIR / "reward_model_progression", nargs="?")
    args = parser.parse_args()

    off_json = args.out_dir / "offline_all13_progression.json"
    if off_json.is_file():
        off_png = args.out_dir / "offline_all13_rm_progression.png"
        plot_offline(off_json, off_png)
        print(f"Saved {off_png}", flush=True)

    sim_json = args.out_dir / "sim_progression_summary.json"
    if sim_json.is_file():
        sim_png = args.out_dir / "sim_closed_loop_rm_progression.png"
        plot_sim(sim_json, sim_png)
        print(f"Saved {sim_png}", flush=True)


if __name__ == "__main__":
    main()
