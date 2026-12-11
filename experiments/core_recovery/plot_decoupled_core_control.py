"""Render 2x2 PIL chart for the decoupled (terminated, truncated, reward) core control."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
RM_DIR = EXP_DIR / "rm_progression"
RANK_DIR = EXP_DIR / "ranking_ablation"
for d in (RM_DIR, RANK_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from cover.paths import RESULTS_DIR  # noqa: E402
from plot_phase2_budget_split import _draw_grouped_bars, _draw_legend_row  # noqa: E402
from plot_rm_progression import _draw_panel, _load_font, _text_size  # noqa: E402

ARM_META = {
    "future_only": ("Future Only (Poisoned Replay)", (234, 88, 12), True),
    "relabel_uniform": ("Relabel + Uniform RLPD", (37, 99, 235), False),
}


def _draw_rotated_ylabel(canvas: Image.Image, rect: tuple[int, int, int, int], text: str, font) -> None:
    x0, y0, _, y1 = rect
    pad_t, pad_b = 58, 76
    cy = int((y0 + pad_t + y1 - pad_b) / 2)
    tmp = Image.new("RGBA", (420, 60), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(tmp)
    tw, th = _text_size(tdraw, text, font)
    tdraw.text((10, 10), text, fill=(51, 65, 85, 255), font=font)
    crop = tmp.crop((0, 0, int(tw + 20), int(th + 20))).rotate(90, expand=True)
    canvas.alpha_composite(crop, dest=(int(x0 + 6), int(cy - crop.height // 2)))


def _curve_series(task_sum: dict, arm_list: list[str]) -> list[dict]:
    arms_d = task_sum["arms"]
    first_arm = arms_d[arm_list[0]]
    pre_rate = float(first_arm["pre_eval_rate_mean"])
    rec_xs = [float(pt["rec_ep"]) for pt in first_arm["eval_curve"]]

    series = [
        {
            "x": [rec_xs[0], rec_xs[-1]],
            "y": [pre_rate, pre_rate],
            "std": None,
            "color": (100, 116, 139),
            "dashed": True,
        }
    ]
    for arm in arm_list:
        if arm not in arms_d:
            continue
        _, col, dashed = ARM_META[arm]
        ec = arms_d[arm]["eval_curve"]
        series.append(
            {
                "x": [float(pt["rec_ep"]) for pt in ec],
                "y": [float(pt["mean_rate"]) for pt in ec],
                "std": [float(pt["se_rate"]) for pt in ec],
                "color": col,
                "dashed": dashed,
            }
        )
    return series


def plot_decoupled_core_control(summary_path: Path, out_png: Path) -> None:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    per_task = data["per_task"]
    cfg = data["config"]
    n_seeds = len(cfg["seeds"])
    rec_eps = int(cfg["recovery_episodes"])
    arms = [a for a in ("future_only", "relabel_uniform") if any(a in t["arms"] for t in per_task.values())]

    W, H = 2240, 1500
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(34, bold=True)
    f_sub = _load_font(22)
    f_title = _load_font(24, bold=True)
    f_axis = _load_font(20, bold=True)
    f_tick = _load_font(17)
    f_leg = _load_font(20, bold=True)
    f_val = _load_font(15, bold=True)

    title = f"Decoupled Core Control: USB Insertion vs. Place-in-Bin Boundary ({n_seeds} Seeds)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 24), title, fill=(15, 23, 42, 255), font=f_head)

    sub = (
        f"Physical done/truncated decoupled from reward (mode={cfg['termination_mode']}, "
        f"bootstrap_on_trunc={cfg.get('bootstrap_on_trunc', True)}) | "
        f"Paired Phase-1 & uniform K={cfg['fixed_k']} delayed batch"
    )
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 70), sub, fill=(71, 85, 105, 255), font=f_sub)

    leg_items = [(ARM_META[a][0], ARM_META[a][1], ARM_META[a][2]) for a in arms]
    leg_items.append((f"Pre-Recovery Baseline", (100, 116, 139), True))
    _draw_legend_row(canvas, leg_items, 114, W, f_leg)

    pw, ph = 1040, 590
    gx, gy = 60, 180

    # Panel A: USB Insertion curve
    if "usb_insertion" in per_task:
        rect_a = (gx, gy, gx + pw, gy + ph)
        _draw_panel(
            canvas,
            rect_a,
            title="Panel A: usb_insertion Held-Out Recovery (+/- 1 SE)",
            xlabel="Recovery Episode",
            ylabel="",
            xlim=(1.0, float(rec_eps)),
            ylim=(0.0, 1.05),
            series=_curve_series(per_task["usb_insertion"], arms),
            y_pct=True,
            font_title=f_title,
            font_axis=f_axis,
            font_tick=f_tick,
        )
        _draw_rotated_ylabel(canvas, rect_a, "Held-Out Success (%)", f_axis)

    # Panel B: place_in_bin curve
    if "place_in_bin" in per_task:
        rect_b = (gx + pw + 40, gy, gx + 2 * pw + 40, gy + ph)
        _draw_panel(
            canvas,
            rect_b,
            title="Panel B: place_in_bin Applicability Boundary (+/- 1 SE)",
            xlabel="Recovery Episode",
            ylabel="",
            xlim=(1.0, float(rec_eps)),
            ylim=(0.0, 1.05),
            series=_curve_series(per_task["place_in_bin"], arms),
            y_pct=True,
            font_title=f_title,
            font_axis=f_axis,
            font_tick=f_tick,
        )
        _draw_rotated_ylabel(canvas, rect_b, "Held-Out Success (%)", f_axis)

    # Panel C: Policy recovery & stability summary (%)
    c_groups = []
    c_vals = {a: [] for a in arms}
    for task_key, short_lbl, stable_key, stable_lbl in (
        ("usb_insertion", "USB", "solved_stable_8of9_rate", "Stab8"),
        ("place_in_bin", "Bin", "solved_stable_7of9_rate", "Stab7"),
    ):
        if task_key not in per_task:
            continue
        t_arms = per_task[task_key]["arms"]
        for metric, m_lbl in (
            ("pre_eval_rate_mean", "Pre"),
            ("last10_eval_rate_mean", "Last10"),
            ("final_eval_rate_mean", "Final"),
            (stable_key, stable_lbl),
        ):
            c_groups.append(f"{short_lbl}\n{m_lbl}".replace("\n", " "))
            for a in arms:
                c_vals[a].append(float(t_arms[a][metric]))

    c_series = [(ARM_META[a][0], ARM_META[a][1], c_vals[a], None) for a in arms]
    rect_c = (gx, gy + ph + 45, gx + pw, gy + 2 * ph + 45)
    _draw_grouped_bars(
        canvas,
        rect_c,
        title="Panel C: Policy Recovery & Threshold Stability (%)",
        ylabel="",
        groups=c_groups,
        series=c_series,
        ylim=(0.0, 1.15),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note="Pre / Last-10 / Final eval success and 3-streak stability (USB >=8/9, Bin >=7/9)",
    )
    _draw_rotated_ylabel(canvas, rect_c, "Rate (%)", f_axis)

    # Panel D: Replay residual FP, Phase-2 new FP/FN, and revoked TP
    d_groups = []
    d_vals = {a: [] for a in arms}
    for task_key, short_lbl in (("usb_insertion", "USB"), ("place_in_bin", "Bin")):
        if task_key not in per_task:
            continue
        t_arms = per_task[task_key]["arms"]
        for metric, m_lbl in (
            ("final_replay_fp_from_phase1_mean", "P1 rFP"),
            ("final_replay_fp_from_phase2_mean", "P2 rFP"),
            ("new_issued_fn_mean", "newFN"),
            ("hist_revoked_tp_mean", "revTP"),
        ):
            d_groups.append(f"{short_lbl} {m_lbl}")
            for a in arms:
                d_vals[a].append(float(t_arms[a][metric]))

    d_max = max((v for vals in d_vals.values() for v in vals), default=1.0)
    ymax_d = max(5.0, float(int(d_max * 1.25) + 1))
    d_series = [(ARM_META[a][0], ARM_META[a][1], d_vals[a], None) for a in arms]
    rect_d = (gx + pw + 40, gy + ph + 45, gx + 2 * pw + 40, gy + 2 * ph + 45)
    _draw_grouped_bars(
        canvas,
        rect_d,
        title="Panel D: Residual FP, Missed Success (FN), & Revoked TP",
        ylabel="",
        groups=d_groups,
        series=d_series,
        ylim=(0.0, ymax_d),
        y_pct=False,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note="Counts per seed over Phase-1 (25 eps) and Phase-2 (55 eps)",
    )
    _draw_rotated_ylabel(canvas, rect_d, "Count / Seed", f_axis)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_png)
    print(f"Saved plot {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summary",
        nargs="?",
        type=Path,
        default=RESULTS_DIR / "decoupled_core_control" / "summary.json",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out_png = args.out if args.out is not None else args.summary.with_name("decoupled_core_control.png")
    plot_decoupled_core_control(args.summary, out_png)


if __name__ == "__main__":
    main()
