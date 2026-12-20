"""Shared Pillow rendering helpers for the benchmark plots."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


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
