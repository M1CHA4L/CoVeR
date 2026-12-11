"""Render publication-quality controlled ranking ablation chart using PIL (2x supersampled)."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
RM_DIR = SCRIPT_DIR.parent / "rm_progression"
if str(RM_DIR) not in sys.path:
    sys.path.insert(0, str(RM_DIR))

from plot_rm_progression import _draw_panel, _load_font, _text_size  # noqa: E402
from cover.paths import RESULTS_DIR  # noqa: E402

RANKER_PALETTE = {
    "random": (148, 163, 184),
    "raw_vlm_ppl": (245, 158, 11),
    "visual_novelty": (37, 99, 235),
    "ood_ppl": (220, 38, 38),
    "ood_ppl_fused": (16, 185, 129),
}

RANKER_LABELS = {
    "random": "Random",
    "raw_vlm_ppl": "Raw VLM-PPL",
    "visual_novelty": "Visual Novelty (DINOv2)",
    "ood_ppl": "OOD-PPL (DINOv2 x PPL)",
    "ood_ppl_fused": "OOD-PPL Fused",
}


def _draw_ranker_legend(canvas: Image.Image, rankers: list[str], y_top: int, width: int, font) -> None:
    draw = ImageDraw.Draw(canvas)
    items = [(RANKER_LABELS.get(r, r), RANKER_PALETTE[r]) for r in rankers]
    item_widths = [_text_size(draw, lbl, font)[0] + 54 for lbl, _ in items]
    tot_w = sum(item_widths) + 28 * (len(items) - 1)
    cx = max(40, (width - tot_w) / 2)
    for (lbl, col), iw in zip(items, item_widths, strict=True):
        draw.line((cx, y_top + 14, cx + 34, y_top + 14), fill=(col[0], col[1], col[2], 255), width=6)
        draw.ellipse((cx + 12, y_top + 9, cx + 22, y_top + 19), fill=(col[0], col[1], col[2], 255), outline=(255, 255, 255, 255), width=2)
        draw.text((cx + 42, y_top + 1), lbl, fill=(30, 41, 59, 255), font=font)
        cx += iw + 28


def plot_ranking_summary(summary_path: Path, out_png: Path) -> None:
    data = json.loads(summary_path.read_text())
    tasks = data["tasks"]
    rankers = data["rankers"]
    per_task = data["per_task"]
    fixed_k = int(data["fixed_k"])

    W, H = 2600, 1440  # 2x supersampled -> 1300x720
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(36, bold=True)
    f_sub = _load_font(23)
    f_title = _load_font(24, bold=True)
    f_axis = _load_font(20, bold=True)
    f_tick = _load_font(18)
    f_leg = _load_font(22, bold=True)

    title = "Controlled Query Ranking Ablation: Visual Novelty vs. OOD-PPL (Fixed Judgment, Termination & K=6)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 24), title, fill=(15, 23, 42, 255), font=f_head)
    sub = "Shared Phase-1 poisoned replay (ep=1..25) -> K=6 confirmations -> Phase-2 recovery (ep=26..70, 5 seeds, oracle stop)"
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 72), sub, fill=(71, 85, 105, 255), font=f_sub)
    _draw_ranker_legend(canvas, rankers, 114, W, f_leg)

    pw, ph = 810, 560
    gx, gy = 45, 185
    for r, task in enumerate(tasks):
        tdict = per_task[task]
        s_elim, s_probe, s_eval = [], [], []
        max_fp = 1.0
        ep_min, ep_max = 25.0, 70.0
        for ranker in rankers:
            d = tdict[ranker]
            col = RANKER_PALETTE[ranker]
            cc = d["confirm_curve"]
            xs_k = [float(pt["k"]) for pt in cc]
            ys_elim = [float(pt["hist_fp_eliminated_mean"] or 0.0) for pt in cc]
            sd_elim = [float(pt["hist_fp_eliminated_std"] or 0.0) for pt in cc]
            max_fp = max(max_fp, max(ys_elim) + 1.0)
            s_elim.append({"x": xs_k[1:], "y": ys_elim[1:], "std": sd_elim[1:], "color": col})

            ys_acc = [float(pt["probe_acc_mean"] or 0.0) for pt in cc]
            sd_acc = [float(pt["probe_acc_std"] or 0.0) for pt in cc]
            ys_tpr = [float(pt["probe_tp_recall_mean"] or 0.0) for pt in cc]
            s_probe.append({"x": xs_k, "y": ys_acc, "std": sd_acc, "color": col})
            s_probe.append({"x": xs_k, "y": ys_tpr, "std": None, "color": col, "dashed": True})

            ec = d["eval_curve"]
            xs_ep = [float(pt["episode"]) for pt in ec]
            ys_ev = [float(pt["eval_rate_mean"]) for pt in ec]
            sd_ev = [float(pt["eval_rate_std"]) for pt in ec]
            ep_min = min(ep_min, min(xs_ep))
            ep_max = max(ep_max, max(xs_ep))
            s_eval.append({"x": xs_ep, "y": ys_ev, "std": sd_ev, "color": col})

        nov_fpc = tdict["visual_novelty"].get("fp_eliminated_per_confirm_mean") or 0.0
        ood_fpc = tdict["ood_ppl"].get("fp_eliminated_per_confirm_mean") or 0.0
        y0 = gy + r * (ph + 48)
        _draw_panel(
            canvas,
            (gx, y0, gx + pw, y0 + ph),
            title=f"{task} — Hist FPs Eliminated (Nov={nov_fpc:.2f}, OOD-PPL={ood_fpc:.2f}/conf)",
            xlabel="Confirmations (k)",
            ylabel="FPs",
            xlim=(1.0, float(fixed_k)),
            ylim=(0.0, float(np.ceil(max_fp / 4.0) * 4.0)),
            series=s_elim,
            y_pct=False,
            font_title=f_title,
            font_axis=f_axis,
            font_tick=f_tick,
        )
        _draw_panel(
            canvas,
            (gx + pw + 35, y0, gx + 2 * pw + 35, y0 + ph),
            title=f"{task} — Probe Acc (solid) & TP Recall (dashed)",
            xlabel="Confirmations (k)",
            ylabel="Rate",
            xlim=(0.0, float(fixed_k)),
            ylim=(0.0, 1.02),
            series=s_probe,
            y_pct=True,
            font_title=f_title,
            font_axis=f_axis,
            font_tick=f_tick,
        )
        _draw_panel(
            canvas,
            (gx + 2 * (pw + 35), y0, gx + 3 * pw + 70, y0 + ph),
            title=f"{task} — Held-Out Policy Recovery",
            xlabel="Episode (Fork @ 25)",
            ylabel="Task",
            xlim=(ep_min, ep_max),
            ylim=(0.0, 1.02),
            series=s_eval,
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
    parser.add_argument("out_dir", type=Path, default=RESULTS_DIR / "ranking_ablation", nargs="?")
    args = parser.parse_args()
    plot_ranking_summary(args.out_dir / "sim_ranking_summary.json", args.out_dir / "ranking_ablation_summary.png")


if __name__ == "__main__":
    main()
