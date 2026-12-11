"""Render 2x2 PIL chart for the unified oracle early-stop uncapped Pareto & query-decay sweep."""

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
from plot_rm_progression import _draw_panel, _load_font, _text_size  # noqa: E402
from cover.paths import RESULTS_DIR  # noqa: E402

ARM_META = {
    "oracle": ("Oracle (100%)", (100, 116, 139), True),
    "raw_vlm": ("Raw VLM (0%)", (148, 163, 184), True),
    "cover_v3_free": ("CoVeR Free", (37, 99, 235), False),
    "ood_ppl_nofuse_th045": ("OOD-PPL NoFuse 0.45", (234, 88, 12), True),
    "ood_ppl_fused_th025": ("OOD-PPL Fused 0.25", (16, 185, 129), False),
    "ood_ppl_fused_th045": ("OOD-PPL Fused 0.45", (139, 92, 246), False),
}
PARETO_LABELS = {
    "oracle": ("Oracle", (-85, -28)),
    "raw_vlm": ("Raw VLM", (12, 8)),
    "cover_v3_free": ("CoVeR Free", (8, -24)),
    "ood_ppl_nofuse_th045": ("NoFuse th=0.45", (-30, 14)),
    "ood_ppl_fused_th025": ("Fused th=0.25", (-75, -28)),
    "ood_ppl_fused_th045": ("Fused th=0.45", (-20, 14)),
}
TASK_LABELS = [
    ("usb_insertion", "USB"),
    ("pick_cube", "Pick"),
    ("push_cube", "Push"),
    ("place_in_bin", "Place"),
    ("stack_cube", "Stack"),
]


def _draw_pareto_panel(
    canvas: Image.Image,
    rect: tuple[int, int, int, int],
    *,
    overall: dict,
    arms: list[str],
    font_title,
    font_axis,
    font_tick,
    font_val,
) -> None:
    x0, y0, x1, y1 = rect
    pad_l, pad_r, pad_t, pad_b = 132, 32, 62, 76
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((px0, py0, px1, py1), fill=(252, 253, 255, 255), outline=(203, 213, 225, 255), width=2)

    for k in range(5):
        frac = k / 4.0
        yv = frac * 1.05
        yp = py1 - frac * (py1 - py0)
        draw.line((px0, yp, px1, yp), fill=(226, 232, 240, 255), width=1)
        ylbl = f"{yv * 100:.0f}%"
        tw, th = _text_size(draw, ylbl, font_tick)
        draw.text((px0 - tw - 12, yp - th / 2), ylbl, fill=(71, 85, 105, 255), font=font_tick)

        xv = frac * 1.05
        xp = px0 + frac * (px1 - px0)
        draw.line((xp, py0, xp, py1), fill=(241, 245, 249, 255), width=1)
        xlbl = f"{xv * 100:.0f}%"
        tw, _ = _text_size(draw, xlbl, font_tick)
        draw.text((xp - tw / 2, py1 + 10), xlbl, fill=(71, 85, 105, 255), font=font_tick)

    def tx(x: float) -> float:
        return px0 + min(1.05, max(0.0, x)) / 1.05 * (px1 - px0)

    def ty(y: float) -> float:
        return py1 - min(1.05, max(0.0, y)) / 1.05 * (py1 - py0)

    # Dashed oracle task line for visual reference
    if "oracle" in overall and overall["oracle"].get("final_eval_rate_mean") is not None:
        yo = ty(float(overall["oracle"]["final_eval_rate_mean"]))
        xp = px0 + 4.0
        while xp < px1 - 4.0:
            draw.line((xp, yo, min(px1 - 2.0, xp + 12.0), yo), fill=(100, 116, 139, 140), width=2)
            xp += 22.0

    pts_for_frontier = []
    for arm in arms:
        d = overall.get(arm)
        if not d or not d.get("runs"):
            continue
        x = float(d.get("human_label_rate_mean") or 0.0)
        y = float(d.get("final_eval_rate_mean") or 0.0)
        col = ARM_META[arm][1]
        cx, cy = tx(x), ty(y)
        pts_for_frontier.append((x, y, cx, cy))
        draw.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=(*col, 255), outline=(255, 255, 255, 255), width=2)

        short_name, (dx, dy) = PARETO_LABELS.get(arm, (arm, (10, -20)))
        txt = f"{short_name} ({x * 100:.0f}%, {y * 100:.0f}%)"
        tw, th = _text_size(draw, txt, font_val)
        lx = min(max(px0 + 8, cx + dx), px1 - tw - 8)
        ly = min(max(py0 + 6, cy + dy), py1 - th - 6)
        draw.text((lx, ly), txt, fill=(15, 23, 42, 255), font=font_val)

    title = "Overall Cost-Performance Pareto Frontier (5 Tasks)"
    tw, _ = _text_size(draw, title, font_title)
    draw.text(((px0 + px1 - tw) / 2, y0 + 12), title, fill=(15, 23, 42, 255), font=font_title)
    xlbl = "Human Label / Query Rate (%)"
    xw, _ = _text_size(draw, xlbl, font_axis)
    draw.text(((px0 + px1 - xw) / 2, py1 + 40), xlbl, fill=(51, 65, 85, 255), font=font_axis)
    draw.text((x0 + 8, (py0 + py1) / 2 - 14), "Task", fill=(51, 65, 85, 255), font=font_axis)


def plot_unified_oracle_uncapped(summary_path: Path, out_png: Path) -> None:
    data = json.loads(summary_path.read_text())
    arms = list(data["arms"])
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
    f_leg = _load_font(18, bold=True)
    f_val = _load_font(14, bold=True)

    title = f"Unified Oracle Early-Stop & Uncapped Auditing ({len(data['tasks'])} Tasks x {n_seeds} Seeds)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 24), title, fill=(15, 23, 42, 255), font=f_head)
    sub = "Strict oracle episode termination across all arms (no shortcut) | No hard query cap -> natural convergence & Pareto frontier"
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 70), sub, fill=(71, 85, 105, 255), font=f_sub)

    leg_items = [(ARM_META[a][0], ARM_META[a][1], ARM_META[a][2]) for a in arms if a in overall]
    _draw_legend_row(canvas, leg_items, 114, W, f_leg)

    pw, ph = 1020, 590
    gx, gy = 60, 180

    # Panel A: Pareto Frontier
    _draw_pareto_panel(
        canvas,
        (gx, gy, gx + pw, gy + ph),
        overall=overall,
        arms=arms,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
    )

    # Panel B: Natural Query-Rate Decay (5 bins across training horizon)
    active_arms = [a for a in arms if a not in ("oracle", "raw_vlm") and a in overall]
    bin_centers = [10.0, 30.0, 50.0, 70.0, 90.0]
    s_decay = []
    max_bin = 0.25
    for arm in active_arms:
        ys = [float(x) for x in overall[arm].get("query_rate_bins_mean", [])]
        sds = [float(x) for x in overall[arm].get("query_rate_bins_std", [])]
        if not ys:
            continue
        max_bin = max(max_bin, max(ys))
        _, col, dashed = ARM_META[arm]
        s_decay.append({
            "x": bin_centers[: len(ys)],
            "y": ys,
            "std": None if dashed else sds,
            "color": col,
            "dashed": dashed,
        })
    _draw_panel(
        canvas,
        (gx + pw + 40, gy, gx + 2 * pw + 40, gy + ph),
        title="Natural Query-Rate Decay Across Training Horizon",
        xlabel="Training Progress (%)",
        ylabel="Rate",
        xlim=(0.0, 100.0),
        ylim=(0.0, min(1.05, max_bin * 1.18)),
        series=s_decay,
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
    )

    # Panel C: Per-task Final Task Success Rate (%)
    g_keys = [k for k, _ in TASK_LABELS] + ["__overall__"]
    g_lbls = [lbl for _, lbl in TASK_LABELS] + ["Overall"]
    s_task = []
    for arm in arms:
        if arm not in overall:
            continue
        vals, lbls = [], []
        for tk in g_keys:
            d = overall[arm] if tk == "__overall__" else per_task.get(tk, {}).get(arm, {})
            v = float(d.get("final_eval_rate_mean") or 0.0)
            vals.append(v)
            lbls.append(f"{v * 100:.0f}")
        s_task.append((ARM_META[arm][0], ARM_META[arm][1], vals, lbls))
    _draw_grouped_bars(
        canvas,
        (gx, gy + ph + 40, gx + pw, gy + 2 * ph + 40),
        title="Held-Out Task Success Rate Under Unified Oracle Stop (%)",
        ylabel="Task",
        groups=g_lbls,
        series=s_task,
        ylim=(0.0, 1.08),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=_load_font(12, bold=True),
        sub_note="Bar values shown in percent (unified oracle early-stop removes Raw VLM shortcut on Stack)",
    )

    # Panel D: Per-task Actual Query Rate (%) for active auditing arms
    s_qrate = []
    max_qr = 0.25
    for arm in active_arms:
        vals, lbls = [], []
        for tk in g_keys:
            d = overall[arm] if tk == "__overall__" else per_task.get(tk, {}).get(arm, {})
            v = float(d.get("query_rate_mean") or 0.0)
            max_qr = max(max_qr, v)
            vals.append(v)
            lbls.append(f"{v * 100:.0f}")
        s_qrate.append((ARM_META[arm][0], ARM_META[arm][1], vals, lbls))
    rfp_note = " | ".join(
        f"{ARM_META[a][0].split()[0]} rfp={overall[a]['final_replay_fp_mean']:.1f}"
        for a in active_arms
        if overall[a].get("final_replay_fp_mean") is not None
    )
    _draw_grouped_bars(
        canvas,
        (gx + pw + 40, gy + ph + 40, gx + 2 * pw + 40, gy + 2 * ph + 40),
        title="Actual Query Rate Across Tasks (Uncapped %)",
        ylabel="Rate",
        groups=g_lbls,
        series=s_qrate,
        ylim=(0.0, min(1.08, max_qr * 1.18)),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=_load_font(13, bold=True),
        sub_note=rfp_note,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").resize((W // 2, H // 2), Image.Resampling.LANCZOS).save(out_png)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, default=RESULTS_DIR / "unified_oracle_uncapped", nargs="?")
    args = parser.parse_args()
    out_png = args.result_dir / "unified_oracle_uncapped.png"
    plot_unified_oracle_uncapped(args.result_dir / "summary.json", out_png)
    print(f"Saved {out_png}", flush=True)


if __name__ == "__main__":
    main()
