"""Render 2x2 PIL summary chart for RoboRewardBench all-13 rigor ablation (Issues 1, 2, 3, 6)."""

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


def plot_vlm_rigor(summary_path: Path, out_png: Path) -> None:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    cold = data["cold_start_ood_ppl_auroc"]
    exp_a = data["exp_a_representation"]
    exp_b = data["exp_b_ipw_loo_isolation"]
    selected_qwen = data["selected_qwen_backend"]
    exp_c = data["exp_c_ordinal_nearmiss_stress"][selected_qwen]
    exp_d = data["exp_d_real_topreward_threshold_sweep"][selected_qwen]

    W, H = 2280, 1560
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_head = _load_font(32, bold=True)
    f_sub = _load_font(20)
    f_title = _load_font(22, bold=True)
    f_axis = _load_font(19, bold=True)
    f_tick = _load_font(16)
    f_leg = _load_font(19, bold=True)
    f_val = _load_font(15, bold=True)

    title = "CoVeR Rigor Ablation: Pure-Qwen Features, IPW-LOO Gate, & Near-Miss Stress (679 Real Videos)"
    tw, _ = _text_size(draw, title, f_head)
    draw.text(((W - tw) / 2, 22), title, fill=(15, 23, 42, 255), font=f_head)

    auroc_str = " | ".join(
        f"{bb}: OOD-AUROC={cold['backends'][bb]['pos_fp_cold_ood_ppl']:.3f}"
        for bb in ("dinov2", "qwen_visual", "qwen_llm_hidden", "qwen_visual_llm")
    )
    sub = f"13 Tasks x 10 Seeds | Selected pure-Qwen: {selected_qwen} | {auroc_str}"
    sw, _ = _text_size(draw, sub, f_sub)
    draw.text(((W - sw) / 2, 66), sub, fill=(71, 85, 105, 255), font=f_sub)

    pw, ph = 1050, 600
    gx, gy = 65, 126

    # Panel A: Representation comparison (holdout F1 at B=8, B=16 + OOD-PPL pos_fp AUROC)
    rect_a = (gx, gy, gx + pw, gy + ph)
    rep_groups = ["DINOv2", "QwenVis", "QwenHid", "QwenVis+Hid"]
    rep_keys = ["dinov2", "qwen_visual", "qwen_llm_hidden", "qwen_visual_llm"]
    a_series = [
        ("Raw VLM (F1)", (148, 163, 184), [exp_a[f"{k}_B16"]["aggregate"]["raw_vlm"]["holdout_f1"] for k in rep_keys], None),
        ("Gate-Lin B=8", (59, 130, 246), [exp_a[f"{k}_B8"]["aggregate"]["gate_linear"]["holdout_f1"] for k in rep_keys], None),
        ("Gate-IPW-LOO B=8", (14, 165, 233), [exp_a[f"{k}_B8"]["aggregate"]["gate_ipw_loo_linear"]["holdout_f1"] for k in rep_keys], None),
        ("Gate-Lin B=16", (37, 99, 235), [exp_a[f"{k}_B16"]["aggregate"]["gate_linear"]["holdout_f1"] for k in rep_keys], None),
        ("Gate-IPW-LOO B=16", (16, 185, 129), [exp_a[f"{k}_B16"]["aggregate"]["gate_ipw_loo_linear"]["holdout_f1"] for k in rep_keys], None),
        ("OOD-PPL AUROC", (245, 158, 11), [cold["backends"][k]["pos_fp_cold_ood_ppl"] for k in rep_keys], None),
    ]
    _draw_grouped_bars(
        canvas,
        rect_a,
        title="Panel A: Feature Representation Holdout F1 & Cold OOD-PPL AUROC",
        ylabel="",
        groups=rep_groups,
        series=a_series,
        ylim=(0.45, 1.05),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note="Bars (L->R): Raw | Gate B8 | IPW-LOO B8 | Gate B16 | IPW-LOO B16 | Cold OOD AUROC",
    )
    _draw_rotated_ylabel(canvas, rect_a, "F1 / AUROC (%)", f_axis)

    # Panel B: IPW & LOO Conformal Isolation on selected pure-Qwen (B=16)
    rect_b = (gx + pw + 45, gy, gx + 2 * pw + 45, gy + ph)
    agg_b = exp_b[f"{selected_qwen}_B16"]["aggregate"]
    b_arms = [
        ("raw_vlm", "Raw", (148, 163, 184)),
        ("cover_v3_linear", "CoVeR", (234, 88, 12)),
        ("cover_v3_loo_linear", "CoVeR-LOO", (245, 158, 11)),
        ("gate_linear", "Gate", (59, 130, 246)),
        ("gate_ipw_linear", "Gate-IPW", (14, 165, 233)),
        ("gate_loo_linear", "Gate-LOO", (37, 99, 235)),
        ("gate_ipw_loo_linear", "IPW-LOO", (16, 185, 129)),
        ("gate_ipw_loo_negprox_linear", "IPW-LOO-NP", (5, 150, 105)),
        ("gate_ipw_loo_rbf", "IPW-LOO-RBF", (139, 92, 246)),
    ]
    b_note = (
        f"q_conf>0: Gate={agg_b['gate_linear']['q_conf_nonzero_rate']*100:.0f}%, "
        f"IPW-LOO={agg_b['gate_ipw_loo_linear']['q_conf_nonzero_rate']*100:.0f}% "
        f"(mean={agg_b['gate_ipw_loo_linear']['q_conf_mean']:.3f}, "
        f"gate={agg_b['gate_ipw_loo_linear']['gate_active_rate']*100:.0f}%)"
    )
    _draw_grouped_bars(
        canvas,
        rect_b,
        title=f"Panel B: IPW Gate & LOO Conformal Isolation ({selected_qwen}, B=16)",
        ylabel="",
        groups=["hAcc (%)", "hF1 (%)", "hRecall (%)"],
        series=[
            (lbl, col, [agg_b[a]["holdout_acc"], agg_b[a]["holdout_f1"], agg_b[a]["holdout_recall"]], None)
            for a, lbl, col in b_arms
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

    # Panel C: Synthetic ordinal near-miss correlated stress test
    rect_c = (gx, gy + ph + 55, gx + pw, gy + 2 * ph + 55)
    c_levels = [
        ("nm_r4_p60", "r4 FP=60%"),
        ("nm_r4_p85", "r4 FP=85%"),
        ("nm_r4_p100", "r4 FP=100%"),
        ("prog_r34_p85", "r3/4 FP=85%"),
    ]
    c_arms = [
        ("raw_vlm", "Raw VLM", (148, 163, 184)),
        ("cover_v3_linear", "CoVeR-Lin", (234, 88, 12)),
        ("gate_linear", "Gate-Lin", (59, 130, 246)),
        ("gate_ipw_loo_linear", "IPW-LOO", (16, 185, 129)),
        ("gate_ipw_loo_negprox_linear", "IPW-LOO-NP", (5, 150, 105)),
    ]
    _draw_grouped_bars(
        canvas,
        rect_c,
        title=f"Panel C: SYNTHETIC Ordinal Near-Miss Stress ({selected_qwen}, B=16)",
        ylabel="",
        groups=[lbl for _, lbl in c_levels],
        series=[
            (
                lbl,
                col,
                [exp_c[k]["aggregate_all13"][a]["holdout_f1"] for k, _ in c_levels],
                None,
            )
            for a, lbl, col in c_arms
        ],
        ylim=(0.35, 1.05),
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
        font_val=f_val,
        sub_note="r=4 FP_rate (r34_p85): Raw=85%, IPW-LOO="
        f"{exp_c['prog_r34_p85']['aggregate_all13']['gate_ipw_loo_linear']['nm_r4_fp_rate']*100:.1f}%",
    )
    _draw_rotated_ylabel(canvas, rect_c, "Holdout F1 (%)", f_axis)

    # Panel D: Real TOPReward threshold sweep (zero synthetic noise)
    rect_d = (gx + pw + 45, gy + ph + 55, gx + 2 * pw + 45, gy + 2 * ph + 55)
    d_entries = sorted(exp_d.items(), key=lambda kv: kv[1]["delta"])
    xs_d = [float(v["delta"]) for _, v in d_entries]
    d_specs = [
        ("raw_vlm", "Raw VLM (Threshold Shift)", (100, 116, 139), True),
        ("cover_v3_linear", "CoVeR-Linear", (234, 88, 12), True),
        ("gate_linear", "Gate-Linear", (37, 99, 235), False),
        ("gate_ipw_loo_linear", "Gate-IPW-LOO", (16, 185, 129), False),
        ("gate_ipw_loo_negprox_linear", "Gate-IPW-LOO-NegProx", (5, 150, 105), False),
    ]
    d_series = [
        {
            "x": xs_d,
            "y": [float(v["aggregate"][a]["holdout_f1"]) for _, v in d_entries],
            "std": None,
            "color": col,
            "dashed": dashed,
        }
        for a, _, col, dashed in d_specs
    ]
    _draw_panel(
        canvas,
        rect_d,
        title=f"Panel D: REAL TOPReward Threshold Sweep (No Synthetic Noise, B=16)",
        xlabel="Threshold Shift vs. Anchor Min (log-prob margin)",
        ylabel="",
        xlim=(min(xs_d) - 0.05, max(xs_d) + 0.05),
        ylim=(0.35, 1.00),
        series=d_series,
        y_pct=True,
        font_title=f_title,
        font_axis=f_axis,
        font_tick=f_tick,
    )
    _draw_rotated_ylabel(canvas, rect_d, "Holdout F1 (%)", f_axis)

    _draw_legend_row(
        canvas,
        [(lbl, col, dashed) for _, lbl, col, dashed in d_specs],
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
        default=RESULTS_DIR / "vlm_rigor_ablation" / "summary.json",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out_png = args.out if args.out is not None else args.summary.with_name("vlm_rigor_ablation.png")
    plot_vlm_rigor(args.summary, out_png)


if __name__ == "__main__":
    main()
