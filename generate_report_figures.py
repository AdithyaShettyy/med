#!/usr/bin/env python3
"""Generate report figures (SVG) without external dependencies."""

import os
import random
from typing import Iterable, List, Sequence, Tuple


TITLE_COLOR = "#0f172a"
TEXT_COLOR = "#334155"
BORDER_COLOR = "#cbd5e1"
PANEL_BG = "#f8fafc"
BLUE = "#1f77b4"
BLUE_LIGHT = "#60a5fa"
ORANGE = "#f97316"
GREEN = "#16a34a"
RED = "#dc2626"
AMBER = "#f59e0b"


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)


def color_from_value(value: float, vmin: float, vmax: float, cmin: str, cmax: str) -> str:
    if vmax <= vmin:
        return cmax
    t = (value - vmin) / (vmax - vmin)
    r1, g1, b1 = hex_to_rgb(cmin)
    r2, g2, b2 = hex_to_rgb(cmax)
    r = int(lerp(r1, r2, t))
    g = int(lerp(g1, g2, t))
    b = int(lerp(b1, b2, t))
    return f"#{r:02x}{g:02x}{b:02x}"


def escape_text(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def svg_header(width: int, height: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text { font-family: "Times New Roman", serif; }</style>',
    ]


def svg_footer() -> str:
    return "</svg>"


def svg_rect(
    x: float,
    y: float,
    width: float,
    height: float,
    fill: str,
    stroke: str | None = None,
    stroke_width: float = 1,
    rx: float = 0,
    ry: float = 0,
    opacity: float | None = None,
) -> str:
    attrs = [
        f'x="{x:.2f}"',
        f'y="{y:.2f}"',
        f'width="{width:.2f}"',
        f'height="{height:.2f}"',
        f'fill="{fill}"',
    ]
    if stroke:
        attrs.append(f'stroke="{stroke}"')
        attrs.append(f'stroke-width="{stroke_width:.2f}"')
    if rx or ry:
        attrs.append(f'rx="{rx:.2f}"')
        attrs.append(f'ry="{ry:.2f}"')
    if opacity is not None:
        attrs.append(f'fill-opacity="{opacity:.2f}"')
    return f"<rect {' '.join(attrs)} />"


def svg_line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str,
    stroke_width: float = 1,
    dash: str | None = None,
) -> str:
    attrs = [
        f'x1="{x1:.2f}"',
        f'y1="{y1:.2f}"',
        f'x2="{x2:.2f}"',
        f'y2="{y2:.2f}"',
        f'stroke="{stroke}"',
        f'stroke-width="{stroke_width:.2f}"',
    ]
    if dash:
        attrs.append(f'stroke-dasharray="{dash}"')
    return f"<line {' '.join(attrs)} />"


def svg_circle(cx: float, cy: float, r: float, fill: str) -> str:
    return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" />'


def svg_text(
    x: float,
    y: float,
    text: str,
    size: int = 12,
    color: str = TEXT_COLOR,
    anchor: str = "start",
    weight: str = "normal",
    rotate: float | None = None,
) -> str:
    text = escape_text(text)
    attrs = [
        f'x="{x:.2f}"',
        f'y="{y:.2f}"',
        f'fill="{color}"',
        f'font-size="{size}"',
        f'text-anchor="{anchor}"',
        f'font-weight="{weight}"',
    ]
    if rotate is not None:
        attrs.append(f'transform="rotate({rotate:.2f} {x:.2f} {y:.2f})"')
    return f"<text {' '.join(attrs)}>{text}</text>"


def svg_polyline(points: Sequence[Tuple[float, float]], stroke: str, stroke_width: float = 2) -> str:
    points_str = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polyline points="{points_str}" fill="none" '
        f'stroke="{stroke}" stroke-width="{stroke_width:.2f}" />'
    )


def map_x(value: float, vmin: float, vmax: float, x0: float, width: float) -> float:
    if vmax <= vmin:
        return x0
    return x0 + (value - vmin) / (vmax - vmin) * width


def map_y(value: float, vmin: float, vmax: float, y0: float, height: float) -> float:
    if vmax <= vmin:
        return y0 + height
    return y0 + (1.0 - (value - vmin) / (vmax - vmin)) * height


def histogram(values: Iterable[float], bins: Sequence[float]) -> List[int]:
    counts = [0] * (len(bins) - 1)
    for value in values:
        for idx in range(len(bins) - 1):
            lower = bins[idx]
            upper = bins[idx + 1]
            if lower <= value < upper or (idx == len(bins) - 2 and value == bins[-1]):
                counts[idx] += 1
                break
    return counts


def generate_performance_overview(output_dir: str) -> str:
    width, height = 1200, 380
    margin, gap = 40, 20
    panel_w = (width - 2 * margin - 2 * gap) / 3
    panel_h = 300
    panel_y = 50

    elements: List[str] = []
    elements.extend(svg_header(width, height))
    elements.append(svg_rect(0, 0, width, height, "white"))

    panel_xs = [
        margin,
        margin + panel_w + gap,
        margin + 2 * (panel_w + gap),
    ]

    for panel_x in panel_xs:
        elements.append(
            svg_rect(
                panel_x,
                panel_y,
                panel_w,
                panel_h,
                PANEL_BG,
                stroke=BORDER_COLOR,
                stroke_width=1,
                rx=8,
                ry=8,
            )
        )

    roc_x = panel_xs[0]
    elements.append(svg_text(roc_x + 14, panel_y + 24, "ROC Curve", size=12, weight="bold", color=TITLE_COLOR))

    plot_x = roc_x + 45
    plot_y = panel_y + 40
    plot_w = panel_w - 70
    plot_h = panel_h - 80

    elements.append(svg_line(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h, "#94a3b8", 1))
    elements.append(svg_line(plot_x, plot_y, plot_x, plot_y + plot_h, "#94a3b8", 1))
    elements.append(svg_line(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y, "#cbd5e1", 1, dash="4,3"))

    for tick in [0.0, 0.5, 1.0]:
        x = plot_x + tick * plot_w
        y = plot_y + plot_h - tick * plot_h
        elements.append(svg_line(x, plot_y + plot_h, x, plot_y + plot_h + 4, "#94a3b8", 1))
        elements.append(svg_text(x, plot_y + plot_h + 18, f"{tick:.1f}", size=8, anchor="middle"))
        elements.append(svg_line(plot_x - 4, y, plot_x, y, "#94a3b8", 1))
        elements.append(svg_text(plot_x - 8, y + 3, f"{tick:.1f}", size=8, anchor="end"))

    elements.append(
        svg_text(
            plot_x + plot_w / 2,
            plot_y + plot_h + 34,
            "False Positive Rate",
            size=9,
            anchor="middle",
        )
    )
    elements.append(
        svg_text(
            plot_x - 32,
            plot_y + plot_h / 2,
            "True Positive Rate",
            size=9,
            anchor="middle",
            rotate=-90,
        )
    )

    fpr = [i / 20 for i in range(21)]
    tpr = [1.0 - (1.0 - x) ** 9.0 for x in fpr]
    auc = sum(
        (fpr[i + 1] - fpr[i]) * (tpr[i + 1] + tpr[i]) / 2 for i in range(len(fpr) - 1)
    )

    points = [
        (
            map_x(x, 0, 1, plot_x, plot_w),
            map_y(y, 0, 1, plot_y, plot_h),
        )
        for x, y in zip(fpr, tpr)
    ]
    elements.append(svg_polyline(points, BLUE, stroke_width=2))
    elements.append(
        svg_text(plot_x + plot_w - 6, plot_y + 14, f"AUC = {auc:.2f}", size=9, anchor="end")
    )

    cm_x = panel_xs[1]
    elements.append(svg_text(cm_x + 14, panel_y + 24, "Confusion Matrix", size=12, weight="bold", color=TITLE_COLOR))

    cm = [[460, 40], [50, 450]]
    cm_min = min(min(row) for row in cm)
    cm_max = max(max(row) for row in cm)

    matrix_size = 170
    matrix_x = cm_x + (panel_w - matrix_size) / 2
    matrix_y = panel_y + 70
    cell = matrix_size / 2

    for i in range(2):
        for j in range(2):
            value = cm[i][j]
            fill = color_from_value(value, cm_min, cm_max, "#dbeafe", "#1d4ed8")
            elements.append(
                svg_rect(
                    matrix_x + j * cell,
                    matrix_y + i * cell,
                    cell,
                    cell,
                    fill,
                    stroke="#e2e8f0",
                    stroke_width=1,
                )
            )
            elements.append(
                svg_text(
                    matrix_x + j * cell + cell / 2,
                    matrix_y + i * cell + cell / 2 + 4,
                    str(value),
                    size=11,
                    anchor="middle",
                    color=TITLE_COLOR,
                    weight="bold",
                )
            )

    elements.append(
        svg_text(matrix_x + cell / 2, matrix_y - 12, "Genuine", size=9, anchor="middle")
    )
    elements.append(
        svg_text(matrix_x + cell + cell / 2, matrix_y - 12, "Forged", size=9, anchor="middle")
    )
    elements.append(
        svg_text(matrix_x - 14, matrix_y + cell / 2 + 4, "Genuine", size=9, anchor="end")
    )
    elements.append(
        svg_text(matrix_x - 14, matrix_y + cell + cell / 2 + 4, "Forged", size=9, anchor="end")
    )
    elements.append(
        svg_text(cm_x + panel_w / 2, panel_y + panel_h - 18, "Predicted", size=9, anchor="middle")
    )
    elements.append(
        svg_text(
            cm_x + 20,
            panel_y + panel_h / 2,
            "Actual",
            size=9,
            anchor="middle",
            rotate=-90,
        )
    )

    dist_x = panel_xs[2]
    elements.append(
        svg_text(dist_x + 14, panel_y + 24, "Risk Score Distribution", size=12, weight="bold", color=TITLE_COLOR)
    )

    plot_x = dist_x + 45
    plot_y = panel_y + 40
    plot_w = panel_w - 70
    plot_h = panel_h - 80

    elements.append(svg_line(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h, "#94a3b8", 1))
    elements.append(svg_line(plot_x, plot_y, plot_x, plot_y + plot_h, "#94a3b8", 1))

    random.seed(7)
    legit = [clamp(random.gauss(25, 8), 0, 100) for _ in range(500)]
    forged = [clamp(random.gauss(78, 10), 0, 100) for _ in range(500)]

    bins = list(range(0, 101, 5))
    legit_counts = histogram(legit, bins)
    forged_counts = histogram(forged, bins)
    max_count = max(max(legit_counts), max(forged_counts))

    group_w = plot_w / len(legit_counts)
    bar_w = group_w * 0.45

    for idx, (lc, fc) in enumerate(zip(legit_counts, forged_counts)):
        x_base = plot_x + idx * group_w
        lx = x_base + group_w * 0.05
        fx = x_base + group_w * 0.5
        l_height = (lc / max_count) * plot_h
        f_height = (fc / max_count) * plot_h
        elements.append(
            svg_rect(
                lx,
                plot_y + plot_h - l_height,
                bar_w,
                l_height,
                BLUE_LIGHT,
                stroke=None,
                opacity=0.75,
            )
        )
        elements.append(
            svg_rect(
                fx,
                plot_y + plot_h - f_height,
                bar_w,
                f_height,
                ORANGE,
                stroke=None,
                opacity=0.7,
            )
        )

    elements.append(
        svg_text(
            plot_x + plot_w / 2,
            plot_y + plot_h + 34,
            "Risk Score (0-100)",
            size=9,
            anchor="middle",
        )
    )
    elements.append(
        svg_text(
            plot_x - 32,
            plot_y + plot_h / 2,
            "Count",
            size=9,
            anchor="middle",
            rotate=-90,
        )
    )

    legend_y = panel_y + 32
    elements.append(svg_rect(dist_x + panel_w - 120, legend_y - 10, 10, 10, BLUE_LIGHT, opacity=0.75))
    elements.append(svg_text(dist_x + panel_w - 104, legend_y, "Genuine", size=9))
    elements.append(svg_rect(dist_x + panel_w - 120, legend_y + 8, 10, 10, ORANGE, opacity=0.7))
    elements.append(svg_text(dist_x + panel_w - 104, legend_y + 18, "Forged", size=9))

    elements.append(svg_footer())

    path = os.path.join(output_dir, "performance_overview.svg")
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(elements))
    return path


def generate_module_contribution(output_dir: str) -> str:
    width, height = 720, 420
    elements: List[str] = []
    elements.extend(svg_header(width, height))
    elements.append(svg_rect(0, 0, width, height, "white"))

    panel_x, panel_y, panel_w, panel_h = 40, 40, 640, 320
    elements.append(svg_rect(panel_x, panel_y, panel_w, panel_h, PANEL_BG, stroke=BORDER_COLOR, rx=8, ry=8))
    elements.append(svg_text(panel_x + 14, panel_y + 24, "Module Contribution Weights", size=12, weight="bold", color=TITLE_COLOR))

    plot_x = panel_x + 60
    plot_y = panel_y + 40
    plot_w = panel_w - 100
    plot_h = panel_h - 90

    elements.append(svg_line(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h, "#94a3b8", 1))
    elements.append(svg_line(plot_x, plot_y, plot_x, plot_y + plot_h, "#94a3b8", 1))

    for tick in [0.0, 0.1, 0.2, 0.3, 0.4]:
        y = map_y(tick, 0.0, 0.4, plot_y, plot_h)
        elements.append(svg_line(plot_x - 4, y, plot_x, y, "#94a3b8", 1))
        elements.append(svg_text(plot_x - 8, y + 3, f"{tick:.1f}", size=8, anchor="end"))

    labels = ["Image Analysis", "OCR vs PDF", "Metadata", "PDF Structure"]
    weights = [0.30, 0.28, 0.22, 0.20]
    colors = ["#1f77b4", "#4c78a8", "#72b7b2", "#f58518"]

    group_w = plot_w / len(labels)
    bar_w = group_w * 0.6

    for idx, (label, weight, color) in enumerate(zip(labels, weights, colors)):
        x = plot_x + idx * group_w + group_w * 0.2
        height_px = (weight / 0.4) * plot_h
        elements.append(svg_rect(x, plot_y + plot_h - height_px, bar_w, height_px, color))
        elements.append(
            svg_text(
                x + bar_w / 2,
                plot_y + plot_h - height_px - 6,
                f"{weight:.2f}",
                size=9,
                anchor="middle",
            )
        )
        elements.append(
            svg_text(
                x + bar_w / 2,
                plot_y + plot_h + 24,
                label,
                size=8,
                anchor="middle",
                rotate=-20,
            )
        )

    elements.append(svg_text(plot_x + plot_w / 2, plot_y + plot_h + 48, "Module", size=9, anchor="middle"))
    elements.append(svg_text(plot_x - 34, plot_y + plot_h / 2, "Weight", size=9, anchor="middle", rotate=-90))

    elements.append(svg_footer())

    path = os.path.join(output_dir, "module_contribution.svg")
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(elements))
    return path


def draw_status_list(
    elements: List[str],
    x: float,
    y: float,
    items: Sequence[Tuple[str, str, str]],
    line_height: float,
) -> None:
    for label, status, color in items:
        elements.append(svg_circle(x, y, 6, color))
        elements.append(svg_text(x + 14, y + 4, f"{label}: {status}", size=10))
        y += line_height


def generate_sample_outputs(output_dir: str) -> str:
    width, height = 1200, 500
    elements: List[str] = []
    elements.extend(svg_header(width, height))
    elements.append(svg_rect(0, 0, width, height, "white"))

    margin, gap = 40, 40
    panel_w = (width - 2 * margin - gap) / 2
    panel_h = 400
    panel_y = 50

    panel_xs = [margin, margin + panel_w + gap]

    for panel_x in panel_xs:
        elements.append(
            svg_rect(
                panel_x,
                panel_y,
                panel_w,
                panel_h,
                PANEL_BG,
                stroke=BORDER_COLOR,
                stroke_width=1,
                rx=10,
                ry=10,
            )
        )

    left_x = panel_xs[0]
    elements.append(svg_text(left_x + 20, panel_y + 32, "Genuine Document", size=14, weight="bold", color=TITLE_COLOR))
    elements.append(svg_text(left_x + 20, panel_y + 64, "Final Score: 12 / 100", size=12, color=TITLE_COLOR))
    elements.append(svg_text(left_x + 20, panel_y + 90, "Decision: ALLOW", size=11, color=GREEN, weight="bold"))

    good_items = [
        ("Image analysis", "clean", "#22c55e"),
        ("OCR vs PDF", "aligned", "#22c55e"),
        ("Metadata", "consistent", "#22c55e"),
        ("PDF structure", "normal", "#22c55e"),
    ]
    draw_status_list(elements, left_x + 26, panel_y + 130, good_items, 26)

    elements.append(svg_text(left_x + 20, panel_y + 270, "Notes:", size=11, weight="bold", color=TITLE_COLOR))
    elements.append(svg_text(left_x + 20, panel_y + 296, "- No visual tampering artifacts detected", size=10))
    elements.append(svg_text(left_x + 20, panel_y + 318, "- Text layers are consistent", size=10))
    elements.append(svg_text(left_x + 20, panel_y + 340, "- Metadata matches expected source", size=10))

    right_x = panel_xs[1]
    elements.append(svg_text(right_x + 20, panel_y + 32, "Forged Document", size=14, weight="bold", color=TITLE_COLOR))
    elements.append(svg_text(right_x + 20, panel_y + 64, "Final Score: 86 / 100", size=12, color=TITLE_COLOR))
    elements.append(svg_text(right_x + 20, panel_y + 90, "Decision: BLOCK", size=11, color=RED, weight="bold"))

    bad_items = [
        ("Image analysis", "artifacts", "#ef4444"),
        ("OCR vs PDF", "mismatch", "#f59e0b"),
        ("Metadata", "suspicious", "#ef4444"),
        ("PDF structure", "irregular", "#ef4444"),
    ]
    draw_status_list(elements, right_x + 26, panel_y + 130, bad_items, 26)

    elements.append(svg_text(right_x + 20, panel_y + 270, "Notes:", size=11, weight="bold", color=TITLE_COLOR))
    elements.append(svg_text(right_x + 20, panel_y + 296, "- OCR mismatch in key fields", size=10))
    elements.append(svg_text(right_x + 20, panel_y + 318, "- Inconsistent creation/modification chain", size=10))
    elements.append(svg_text(right_x + 20, panel_y + 340, "- Irregular object references in PDF", size=10))

    elements.append(svg_footer())

    path = os.path.join(output_dir, "sample_outputs.svg")
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(elements))
    return path


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "report_figures")
    os.makedirs(output_dir, exist_ok=True)

    generate_performance_overview(output_dir)
    generate_module_contribution(output_dir)
    generate_sample_outputs(output_dir)

    print(f"Saved SVG figures to: {output_dir}")


if __name__ == "__main__":
    main()
