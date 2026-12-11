"""Render 2x2 PIL chart for the place_in_bin K=0/1/2/6 random vs. visual_novelty sweep."""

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

K_COLORS = {
    0: (148, 163, 184),
    1: (245, 158, 11),
    2: (16, 185, 129),
    6: (37, 99, 235),
}


def _draw_legend_row(canvas: Image.Image, items: list[tuple[str, tuple[int, int, int], bool]], y_top: int, width: int, font) -> None:
    draw = ImageDraw.Draw(canvas)
    item_widths = [_text_size(draw, lbl, font)[0] + 54 for lbl, _, _ in items]
    tot_w = sum(item_widths) + 22 * (len(items) - 1)
    cx = max(30, (width - tot_w) / 2)
    for (lbl, col, dashed), iw in zip(items, item_widths, strict=True):
        if dashed:
            draw.line((cx, y_top + 14, cx + 13, y_top + 14), fill=(col[0], col[1], col[2], 255), width=5)
            draw.line((cx + 19, y_top + 14, cx + 34, y_top + 14), fill=(col[0], col[1], col[2], 255), width=5)
        else:
            draw.line((cx, y_top + 14, cx + 34, y_top + 14), fill=(col[0], col[1], col[2], 255), width=6)
            draw.ellipse((cx + 12, y_top + 9, cx + 22, y_top + 19), fill=(col[0], col[1], col[2], 255), outline=(255, 255, 255, 255), width=2)
        draw.text((cx + 42, y_top + 1), lbl, fill=(30, 41, 59, 255), font=font)
        cx += iw + 22


def plot_k_sweep(summary_path: Path, out_png: Path) -> None:
    data = json.loads(summary_path.read_text())
    agg = data["aggregate"]
    ks = [int(k) for k in data["ks"]]
    n_seeds = len(data["seeds"])

    W, H = 2200, 1480
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(34, bold=True)
    f_sub = _load_font(22)
    f_title = _load_font(24, bold=True)
    f_axis = _load_font(20, bold=True)
    f_tick = _load_font(18)
    f_leg = _load_font(19, bold=True)

    title = f"place_in_bin K=0/1/2/6 Confirmation Sweep: Visual Novelty vs. Random ({n_seeds} Seeds)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 24), title, fill=(15, 23, 42, 255), font=f_head)
    sub = "Shared Phase-1 checkpoint (ep=1..25) | Unified conformal judgment & oracle stop | Solid = Visual Novelty, Dashed = Random"
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 70), sub, fill=(71, 85, 105, 255), font=f_sub)

    leg_items = [
        ("K=0 None", K_COLORS[0], False),
        ("K=1 Random", K_COLORS[1], True),
        ("K=1 Visual Nov", K_COLORS[1], False),
        ("K=2 Random", K_COLORS[2], True),
        ("K=2 Visual Nov", K_COLORS[2], False),
        ("K=6 Random", K_COLORS[6], True),
        ("K=6 Visual Nov", K_COLORS[6], False),
    ]
    _draw_legend_row(canvas, leg_items, 114, W, f_leg)

    # Panel A: Closed-loop recovery curves
    s_curves = []
    if "k0_none" in agg:
        ec = agg["k0_none"]["eval_curve"]
        s_curves.append({
            "x": [float(pt["episode"]) for pt in ec],
            "y": [float(pt["eval_rate_mean"]) for pt in ec],
            "std": [float(pt["eval_rate_std"]) for pt in ec],
            "color": K_COLORS[0],
        })
    for k in ks:
        if k == 0:
            continue
        for ranker, dashed in (("random", True), ("visual_novelty", False)):
            arm = f"k{k}_{ranker}"
            if arm not in agg:
                continue
            ec = agg[arm]["eval_curve"]
            s_curves.append({
                "x": [float(pt["episode"]) for pt in ec],
                "y": [float(pt["eval_rate_mean"]) for pt in ec],
                "std": None if dashed else [float(pt["eval_rate_std"]) for pt in ec],
                "color": K_COLORS[k],
                "dashed": dashed,
            })

    # Panels B, C, D: metrics vs K (using k0_none at K=0 for both lines)
    xs_k = [float(k) for k in ks]

    def _k_vals(ranker: str, key: str) -> tuple[list[float], list[float]]:
        ys, sds = [], []
        for k in ks:
            arm = "k0_none" if k == 0 else f"k{k}_{ranker}"
            v = agg[arm].get(f"{key}_mean")
            sd = agg[arm].get(f"{key}_std")
            ys.append(0.0 if v is None else float(v))
            sds.append(0.0 if sd is None else float(sd))
        return ys, sds

    nov_col = (37, 99, 235)
    rnd_col = (234, 88, 12)

    y_l3_nov, sd_l3_nov = _k_vals("visual_novelty", "last3_eval_rate")
    y_l3_rnd, sd_l3_rnd = _k_vals("random", "last3_eval_rate")
    y_s7_nov, _ = _k_vals("visual_novelty", "solved_stable_7of9")
    y_s7_rnd, _ = _k_vals("random", "solved_stable_7of9")
    s_rec_k = [
        {"x": xs_k, "y": y_l3_nov, "std": sd_l3_nov, "color": nov_col},
        {"x": xs_k, "y": y_l3_rnd, "std": sd_l3_rnd, "color": rnd_col},
        {"x": xs_k, "y": y_s7_nov, "std": None, "color": nov_col, "dashed": True},
        {"x": xs_k, "y": y_s7_rnd, "std": None, "color": rnd_col, "dashed": True},
    ]

    y_nfp_nov, sd_nfp_nov = _k_vals("visual_novelty", "new_issued_fp")
    y_nfp_rnd, sd_nfp_rnd = _k_vals("random", "new_issued_fp")
    y_rfp_nov, _ = _k_vals("visual_novelty", "final_replay_fp")
    y_rfp_rnd, _ = _k_vals("random", "final_replay_fp")
    max_fp = max(max(y_nfp_nov + y_nfp_rnd + y_rfp_nov + y_rfp_rnd) + 3.0, 10.0)
    s_fp_k = [
        {"x": xs_k, "y": y_nfp_nov, "std": sd_nfp_nov, "color": nov_col},
        {"x": xs_k, "y": y_nfp_rnd, "std": sd_nfp_rnd, "color": rnd_col},
        {"x": xs_k, "y": y_rfp_nov, "std": None, "color": nov_col, "dashed": True},
        {"x": xs_k, "y": y_rfp_rnd, "std": None, "color": rnd_col, "dashed": True},
    ]

    # Panel D: Hist TP Retention (k>0) & New TP Recall (all k)
    xs_pos = [float(k) for k in ks if k > 0]
    y_tpret_nov = [float(agg[f"k{k}_visual_novelty"]["hist_tp_retention_rate_mean"] or 0.0) for k in ks if k > 0]
    y_tpret_rnd = [float(agg[f"k{k}_random"]["hist_tp_retention_rate_mean"] or 0.0) for k in ks if k > 0]
    y_ntpr_nov, sd_ntpr_nov = _k_vals("visual_novelty", "new_tp_recall")
    y_ntpr_rnd, sd_ntpr_rnd = _k_vals("random", "new_tp_recall")
    s_tp_k = [
        {"x": xs_pos, "y": y_tpret_nov, "std": None, "color": nov_col},
        {"x": xs_pos, "y": y_tpret_rnd, "std": None, "color": rnd_col},
        {"x": xs_k, "y": y_ntpr_nov, "std": sd_ntpr_nov, "color": nov_col, "dashed": True},
        {"x": xs_k, "y": y_ntpr_rnd, "std": sd_ntpr_rnd, "color": rnd_col, "dashed": True},
    ]

    pw, ph = 1020, 590
    gx, gy = 60, 180
    _draw_panel(
        canvas,
        (gx, gy, gx + pw, gy + ph),
        title="Held-Out Policy Recovery Curves (ep=25..70)",
        xlabel="Episode (Fork @ 25)",
        ylabel="Task",
        xlim=(25.0, 70.0),
        ylim=(0.0, 1.02),
        series=s_curves,
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
    )
    _draw_panel(
        canvas,
        (gx + pw + 40, gy, gx + 2 * pw + 40, gy + ph),
        title="Last-3 Eval (solid) & Stable 7/9 (dashed) vs. K (Blue=Nov, Orange=Rand)",
        xlabel="Confirmations (K)",
        ylabel="Rate",
        xlim=(0.0, float(max(ks))),
        ylim=(0.0, 1.02),
        series=s_rec_k,
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
    )
    _draw_panel(
        canvas,
        (gx, gy + ph + 40, gx + pw, gy + 2 * ph + 40),
        title="New Issued FP (solid) & Final Replay FP (dashed) vs. K",
        xlabel="Confirmations (K)",
        ylabel="FPs",
        xlim=(0.0, float(max(ks))),
        ylim=(0.0, max_fp),
        series=s_fp_k,
        y_pct=False,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
    )
    _draw_panel(
        canvas,
        (gx + pw + 40, gy + ph + 40, gx + 2 * pw + 40, gy + 2 * ph + 40),
        title="Hist TP Retention (solid) & New TP Recall (dashed) vs. K",
        xlabel="Confirmations (K)",
        ylabel="Rate",
        xlim=(0.0, float(max(ks))),
        ylim=(0.0, 1.02),
        series=s_tp_k,
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").resize((W // 2, H // 2), Image.Resampling.LANCZOS).save(out_png)
    print(f"Saved {out_png}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, default=RESULTS_DIR / "place_in_bin_k_sweep", nargs="?")
    args = parser.parse_args()
    plot_k_sweep(args.out_dir / "summary.json", args.out_dir / "place_in_bin_k_sweep.png")


if __name__ == "__main__":
    main()
