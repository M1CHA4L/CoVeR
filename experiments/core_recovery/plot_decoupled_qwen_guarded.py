"""Render N_rows x 2_cols PIL chart for pure-Qwen single-model decoupled convergence."""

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

TASK_ORDER = ("usb_insertion", "pick_cube", "push_cube", "place_in_bin")
ARM_META = {
    "future_only": ("Future Only (Poisoned)", (234, 88, 12), True),
    "relabel_uniform": ("Relabel Legacy (In-Sample)", (245, 158, 11), True),
    "relabel_guarded_insample": ("Guarded IPW (In-Sample)", (37, 99, 235), False),
    "relabel_guarded_loo_negprox": ("Guarded IPW-LOO-NegProx", (16, 185, 129), False),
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


def plot_decoupled_qwen_guarded(summary_path: Path, out_png: Path) -> None:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    per_task = data["per_task"]
    cfg = data["config"]
    n_seeds = len(cfg["seeds"])
    rec_eps = int(cfg["recovery_episodes"])
    backend = cfg.get("feature_backend", "qwen_visual")
    tasks = [t for t in TASK_ORDER if t in per_task]
    for t in sorted(per_task):
        if t not in tasks:
            tasks.append(t)
    arms = [a for a in ARM_META if any(a in t["arms"] for t in per_task.values())]

    n_rows = max(1, len(tasks))
    pw, ph = 1050, 570
    row_gap = 55
    gx, gy = 65, 174
    W = 2280
    H = gy + n_rows * ph + (n_rows - 1) * row_gap + 56

    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(33, bold=True)
    f_sub = _load_font(21)
    f_title = _load_font(22, bold=True)
    f_axis = _load_font(19, bold=True)
    f_tick = _load_font(16)
    f_leg = _load_font(19, bold=True)
    f_val = _load_font(15, bold=True)

    title = f"Single-Model Qwen3-VL Decoupled Convergence ({backend}, {len(tasks)} Tasks x {n_seeds} Seeds)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 24), title, fill=(15, 23, 42, 255), font=f_head)

    sub = (
        f"DINOv2 Loaded={cfg.get('dinov2_loaded', False)} | mode={cfg['termination_mode']}, "
        f"bootstrap_on_trunc={cfg.get('bootstrap_on_trunc', False)}, uniform K={cfg['fixed_k']} delayed feedback"
    )
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 68), sub, fill=(71, 85, 105, 255), font=f_sub)

    leg_items = [(ARM_META[a][0], ARM_META[a][1], ARM_META[a][2]) for a in arms]
    leg_items.append(("Pre-Recovery Baseline", (100, 116, 139), True))
    _draw_legend_row(canvas, leg_items, 112, W, f_leg)

    for r_idx, task in enumerate(tasks):
        ry = gy + r_idx * (ph + row_gap)
        t_sum = per_task[task]
        t_arms = t_sum["arms"]
        left_tag = chr(ord("A") + 2 * r_idx)
        right_tag = chr(ord("A") + 2 * r_idx + 1)

        rect_l = (gx, ry, gx + pw, ry + ph)
        _draw_panel(
            canvas,
            rect_l,
            title=f"Panel {left_tag}: {task} Held-Out Recovery (+/- 1 SE)",
            xlabel="Recovery Episode",
            ylabel="",
            xlim=(1.0, float(rec_eps)),
            ylim=(0.0, 1.05),
            series=_curve_series(t_sum, arms),
            y_pct=True,
            font_title=f_title,
            font_axis=f_axis,
            font_tick=f_tick,
        )
        _draw_rotated_ylabel(canvas, rect_l, "Held-Out Success (%)", f_axis)

        stable_key = "solved_stable_7of9_rate" if task == "place_in_bin" else "solved_stable_8of9_rate"
        stable_lbl = "Stab7 (%)" if task == "place_in_bin" else "Stab8 (%)"
        groups = ["Last10 (%)", "Final (%)", stable_lbl, "AUC (%)"]
        series = [
            (
                ARM_META[a][0],
                ARM_META[a][1],
                [
                    float(t_arms[a]["last10_eval_rate_mean"]),
                    float(t_arms[a]["final_eval_rate_mean"]),
                    float(t_arms[a][stable_key]),
                    float(t_arms[a]["recovery_auc_mean"]),
                ],
                None,
            )
            for a in arms
        ]
        last_arm = arms[-1]
        note = (
            "rFP=" + "/".join(f"{t_arms[a]['final_replay_fp_mean']:.1f}" for a in arms)
            + " | newFN=" + "/".join(f"{t_arms[a]['new_issued_fn_mean']:.1f}" for a in arms)
            + f" | q_conf={t_arms[last_arm]['q_conf_mean']:.3f}, gate={t_arms[last_arm]['gate_active_mean']*100:.0f}%"
        )
        rect_r = (gx + pw + 45, ry, gx + 2 * pw + 45, ry + ph)
        _draw_grouped_bars(
            canvas,
            rect_r,
            title=f"Panel {right_tag}: {task} Recovery & Gate Summary (%)",
            ylabel="",
            groups=groups,
            series=series,
            ylim=(0.0, 1.15),
            y_pct=True,
            font_title=f_title,
            font_axis=f_axis,
            font_tick=f_tick,
            font_val=f_val,
            sub_note=note,
        )
        _draw_rotated_ylabel(canvas, rect_r, "Rate (%)", f_axis)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_png)
    print(f"Saved {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summary",
        nargs="?",
        type=Path,
        default=RESULTS_DIR / "decoupled_qwen_guarded" / "summary.json",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out_png = args.out if args.out is not None else args.summary.with_name("decoupled_qwen_guarded.png")
    plot_decoupled_qwen_guarded(args.summary, out_png)


if __name__ == "__main__":
    main()
