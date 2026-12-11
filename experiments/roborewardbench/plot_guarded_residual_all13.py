"""Render 2x2 PIL chart for the guarded residual verifier ablation on RoboRewardBench all-13."""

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


def plot_ablation(summary_path: Path, out_png: Path) -> None:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    real = data["real_roborewardbench_all13"]
    stress = data["synthetic_vlm_strength_stress_qwen_b16"]

    W, H = 2280, 1540
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(32, bold=True)
    f_sub = _load_font(21)
    f_title = _load_font(23, bold=True)
    f_axis = _load_font(19, bold=True)
    f_tick = _load_font(16)
    f_leg = _load_font(19, bold=True)
    f_val = _load_font(15, bold=True)

    mode = data.get("mode", "strict_no_restore")
    if mode == "decoupled_restore":
        title = "Decoupled-Restore Guarded CoVeR (Qwen3-VL Features): RoboRewardBench All-13"
        sub = "679 Real Videos x 10 Seeds | LOO Do-No-Harm Gate + Gated 0->1 Restore + Residual Prior + NegProx"
        step_arms = [
            ("raw_vlm", "Raw VLM", (148, 163, 184)),
            ("cover_v3_linear", "CoVeR-Lin", (234, 88, 12)),
            ("gate_linear", "Gate-Lin", (37, 99, 235)),
            ("gate_rbf", "Gate-RBF", (59, 130, 246)),
            ("resid_gate_linear_norest", "ResNoR-Lin", (100, 116, 139)),
            ("resid_gate_linear", "ResGate-Lin", (14, 165, 233)),
            ("gate_negprox_linear", "GateNP-Lin", (16, 185, 129)),
            ("full_rbf", "Full-RBF", (5, 150, 105)),
        ]
        bar_note = "Bars (L->R): Raw | CoVeR-Lin | Gate-Lin | Gate-RBF | ResNoR | ResGate | GateNP | Full-RBF"
        c_tasks = [
            ("berkeley_fanuc_box", "FanucBox"),
            ("stanford_hydra_toast", "HydraToast"),
            ("roboturk_laundry", "Laundry"),
        ]
        c_arms = [
            ("raw_vlm", "Raw VLM", (148, 163, 184)),
            ("cover_v3_linear", "CoVeR-Lin", (234, 88, 12)),
            ("resid_gate_linear_norest", "ResNoR-Lin", (100, 116, 139)),
            ("gate_linear", "Gate-Lin", (37, 99, 235)),
            ("gate_negprox_linear", "GateNP-Lin", (16, 185, 129)),
            ("full_rbf", "Full-RBF", (5, 150, 105)),
        ]
        c_title = "Panel C: VLM-FN Rescue & Recall-Drop Real Tasks (Qwen3-VL B=16)"
        c_metrics = ("holdout_recall", "holdout_acc", "Rec", "Acc", "Recall / Acc (%)")
        c_note = "Bars (L->R): Raw | CoVeR-Lin | ResNoRest | Gate-Lin | GateNP-Lin | Full-RBF"
        stress_specs = [
            ("raw_vlm", "Raw VLM (Identity)", (100, 116, 139), True),
            ("cover_v3_linear", "CoVeR-Linear", (234, 88, 12), True),
            ("gate_linear", "Gate-Lin (+Restore)", (37, 99, 235), False),
            ("resid_gate_linear", "ResGate-Lin", (14, 165, 233), False),
            ("gate_negprox_linear", "GateNP-Lin", (16, 185, 129), False),
            ("full_rbf", "Full-RBF", (5, 150, 105), False),
        ]
    else:
        title = "Guarded Residual CoVeR (Qwen3-VL Features): RoboRewardBench All-13 Stepwise Ablation"
        sub = "679 Real Videos x 10 Seeds | VLM Residual Prior + Closed-Form LOO Do-No-Harm Gate + Neg-Proximity Revoke"
        step_arms = [
            ("raw_vlm", "Raw VLM", (148, 163, 184)),
            ("cover_v3_linear", "CoVeR-Lin", (234, 88, 12)),
            ("cover_v3_rbf", "CoVeR-RBF", (245, 158, 11)),
            ("resid_linear", "+Resid-Lin", (56, 189, 248)),
            ("resid_rbf", "+Resid-RBF", (14, 165, 233)),
            ("resid_gate_rbf", "+Gate-RBF", (37, 99, 235)),
            ("full_linear", "+NegProx-Lin", (16, 185, 129)),
            ("full_rbf", "+NegProx-RBF", (5, 150, 105)),
        ]
        bar_note = "Bars (L->R): Raw | CoVeR-Lin | CoVeR-RBF | Resid-Lin | Resid-RBF | Gate-RBF | Full-Lin | Full-RBF"
        c_tasks = [
            ("cmu_pickup_yellow", "YellowCube"),
            ("roboturk_laundry", "Laundry"),
            ("austin_franka_gear", "FrankaGear"),
        ]
        c_arms = [
            ("raw_vlm", "Raw VLM", (148, 163, 184)),
            ("cover_v3_linear", "CoVeR-Lin", (234, 88, 12)),
            ("resid_gate_rbf", "Gate-RBF", (37, 99, 235)),
            ("full_rbf", "Full-RBF", (5, 150, 105)),
        ]
        c_title = "Panel C: Hard Recall-Drop Real Tasks (Qwen3-VL B=16)"
        c_metrics = ("holdout_recall", "holdout_f1", "Rec", "F1", "Recall / F1 (%)")
        c_note = "Bars (L->R): Raw VLM | CoVeR-Lin | Resid+Gate-RBF | Full-RBF (NegProx)"
        stress_specs = [
            ("raw_vlm", "Raw VLM (Identity)", (100, 116, 139), True),
            ("cover_v3_linear", "CoVeR-Linear", (234, 88, 12), True),
            ("resid_gate_rbf", "Resid + Gate (RBF)", (37, 99, 235), False),
            ("full_rbf", "Full-RBF (+NegProx)", (5, 150, 105), False),
        ]

    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 24), title, fill=(15, 23, 42, 255), font=f_head)

    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 68), sub, fill=(71, 85, 105, 255), font=f_sub)

    pw, ph = 1050, 600
    gx, gy = 65, 130

    # Panel A: qwen_vl B=8
    agg_b8 = real["qwen_vl_B8"]["aggregate"]
    rect_a = (gx, gy, gx + pw, gy + ph)
    _draw_grouped_bars(
        canvas,
        rect_a,
        title="Panel A: Qwen3-VL B=8 Stepwise Ablation",
        ylabel="",
        groups=["hAcc (%)", "hF1 (%)", "hRecall (%)"],
        series=[
            (lbl, col, [agg_b8[a]["holdout_acc"], agg_b8[a]["holdout_f1"], agg_b8[a]["holdout_recall"]], None)
            for a, lbl, col in step_arms
        ],
        ylim=(0.0, 1.12),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note=bar_note,
    )
    _draw_rotated_ylabel(canvas, rect_a, "Score (%)", f_axis)

    # Panel B: qwen_vl B=16
    agg_b16 = real["qwen_vl_B16"]["aggregate"]
    rect_b = (gx + pw + 45, gy, gx + 2 * pw + 45, gy + ph)
    b_note = (
        f"hFP: Raw={agg_b16['raw_vlm']['holdout_fp']:.1f}, CoVeR-Lin={agg_b16['cover_v3_linear']['holdout_fp']:.1f}, "
        f"{step_arms[2][1]}={agg_b16[step_arms[2][0]]['holdout_fp']:.1f}, Full-RBF={agg_b16['full_rbf']['holdout_fp']:.1f}"
    )
    _draw_grouped_bars(
        canvas,
        rect_b,
        title="Panel B: Qwen3-VL B=16 Stepwise Ablation",
        ylabel="",
        groups=["hAcc (%)", "hF1 (%)", "hRecall (%)"],
        series=[
            (lbl, col, [agg_b16[a]["holdout_acc"], agg_b16[a]["holdout_f1"], agg_b16[a]["holdout_recall"]], None)
            for a, lbl, col in step_arms
        ],
        ylim=(0.0, 1.12),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note=b_note,
    )
    _draw_rotated_ylabel(canvas, rect_b, "Score (%)", f_axis)

    # Panel C: Highlighted real tasks (qwen_vl B=16)
    pt16 = real["qwen_vl_B16"]["per_task"]
    c_groups = []
    c_vals = {a: [] for a, _, _ in c_arms}
    m1, m2, l1, l2, c_ylab = c_metrics
    for tk, tlbl in c_tasks:
        c_groups.extend([f"{tlbl} {l1}", f"{tlbl} {l2}"])
        for a, _, _ in c_arms:
            c_vals[a].extend([pt16[tk][a][m1], pt16[tk][a][m2]])

    rect_c = (gx, gy + ph + 55, gx + pw, gy + 2 * ph + 55)
    _draw_grouped_bars(
        canvas,
        rect_c,
        title=c_title,
        ylabel="",
        groups=c_groups,
        series=[(lbl, col, c_vals[a], None) for a, lbl, col in c_arms],
        ylim=(0.0, 1.15),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note=c_note,
    )
    _draw_rotated_ylabel(canvas, rect_c, c_ylab, f_axis)

    # Panel D: Synthetic VLM-strength stress curve (qwen_vl B=16)
    levels = [("acc_60", 60.0), ("acc_80", 80.0), ("acc_90", 90.0), ("acc_96", 96.0)]
    xs = [lvl[1] for lvl in levels]
    d_series = []
    for a, _, col, dashed in stress_specs:
        ys = [float(stress[k]["aggregate"][a]["holdout_acc"]) for k, _ in levels]
        d_series.append({"x": xs, "y": ys, "std": None, "color": col, "dashed": dashed})

    rect_d = (gx + pw + 45, gy + ph + 55, gx + 2 * pw + 45, gy + 2 * ph + 55)
    _draw_panel(
        canvas,
        rect_d,
        title="Panel D: Synthetic VLM Strength Stress (Real Qwen Clips, B=16)",
        xlabel="Synthetic VLM Accuracy (%)",
        ylabel="",
        xlim=(58.0, 98.0),
        ylim=(0.55, 1.02),
        series=d_series,
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
    )
    _draw_rotated_ylabel(canvas, rect_d, "Holdout Acc (%)", f_axis)

    # Bottom shared legend
    _draw_legend_row(
        canvas,
        [(lbl, col, dashed) for _, lbl, col, dashed in stress_specs],
        gy + 2 * ph + 80,
        W,
        f_leg,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_png)
    print(f"Saved {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summary",
        nargs="?",
        type=Path,
        default=RESULTS_DIR / "guarded_residual_ablation" / "summary.json",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out_png = args.out if args.out is not None else args.summary.with_name("guarded_residual_ablation.png")
    plot_ablation(args.summary, out_png)


if __name__ == "__main__":
    main()
