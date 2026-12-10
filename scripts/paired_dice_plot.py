#!/usr/bin/env python3
"""Render the README and website's paired Dice plot from verified paper values.

Run ``python scripts/paired_dice_plot.py`` from any directory. To recompute
the archived values from the paired per-image Dice records, use paper_tables.py.
"""

import json
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reference" / "expected_numbers.json"
OUTPUT = ROOT / "docs" / "assets" / "evidence"
MINIMUM, MAXIMUM = -3, 3
INK, MUTED, RED, ORANGE = "#2b1d21", "#655154", "#ac193d", "#a64517"


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def label(px, py, value, *, size=15, colour=INK, weight=400, anchor="start"):
    return (f'<text x="{px:.2f}" y="{py}" fill="{colour}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')


def line(x1, y1, x2, y2, colour, width=1, *, dotted=False):
    dash = ' stroke-dasharray="4 4"' if dotted else ""
    return (f'<path d="M{x1:.2f} {y1}L{x2:.2f} {y2}" fill="none" stroke="{colour}" '
            f'stroke-width="{width}"{dash}/>')


def render(rows, *, compact):
    if compact:
        width, height = 360, 404
        left, right, axis_y = 25, 335, 350
        positions = (137, 191, 261, 315)
    else:
        width, height = 560, 401
        left, right, axis_y = 261, 529, 327
        positions = (123, 177, 249, 303)

    def x(value):
        return left + (value - MINIMUM) / (MAXIMUM - MINIMUM) * (right - left)

    description = ". ".join(
        f"{name}, {signed(row['diff'])}, 90% CI {signed(row['ci90'][0])} to {signed(row['ci90'][1])}"
        for name, row in rows
    )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        '<title id="title">Paired Dice differences on the MedCLIPSeg benchmark</title>',
        f'<desc id="description">{escape(description)}. The post hoc margin is minus two Dice points.</desc>',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
        "<g font-family=\"system-ui, 'Segoe UI', Arial, sans-serif\">",
    ]
    if compact:
        svg.extend([
            label(18, 30, "Paired Dice differences", size=22, weight=680),
            label(18, 52, "REFORM minus MedCLIPSeg re-run", size=14, colour=MUTED),
            label(18, 71, "90% confidence intervals", size=14, colour=MUTED),
        ])
    else:
        svg.extend([
            label(23, 35, "Paired Dice differences", size=25, weight=680),
            label(23, 61, "REFORM minus MedCLIPSeg re-run · 90% confidence intervals", size=15, colour=MUTED),
        ])
    svg.extend([
        label(x(-2), 91, "−2 margin", size=13, colour=ORANGE, anchor="middle"),
        label(x(0), 91, "No difference", size=13, colour=MUTED, anchor="middle"),
        line(23, 212, right, 212, "#e7d8d6"),
        line(x(-2), 100, x(-2), axis_y, ORANGE, 1.4, dotted=True),
        line(x(0), 100, x(0), axis_y, "#998184", 1.4),
        line(left, axis_y, right, axis_y, "#998184"),
    ])
    for tick in range(MINIMUM, MAXIMUM + 1):
        px = x(tick)
        svg.append(line(px, axis_y, px, axis_y + 5, "#998184"))
        formatted = "0" if tick == 0 else f"{tick:+d}".replace("-", "−")
        svg.append(label(px, axis_y + 24, formatted, size=14, colour=MUTED, anchor="middle"))
    for (name, row), py in zip(rows, positions, strict=True):
        lo, hi = row["ci90"]
        estimate = row["diff"]
        if not MINIMUM <= lo <= estimate <= hi <= MAXIMUM:
            raise ValueError(f"Plot range does not cover {name}: {row}")
        interval = f"{signed(estimate)}  [{signed(lo)}, {signed(hi)}]"
        if compact:
            svg.extend([
                f'<rect x="18" y="{py - 33}" width="324" height="22" fill="#fff"/>',
                label(18, py - 17, name, size=14, weight=650),
                label(342, py - 17, interval, size=13, colour=MUTED, anchor="end"),
            ])
        else:
            svg.extend([
                label(23, py - 4, name, size=17, weight=650),
                label(23, py + 16, interval, size=15, colour=MUTED),
            ])
        svg.extend([
            line(x(lo), py, x(hi), py, RED, 2.4),
            line(x(lo), py - 5, x(lo), py + 5, RED, 1.5),
            line(x(hi), py - 5, x(hi), py + 5, RED, 1.5),
            f'<circle cx="{x(estimate):.2f}" cy="{py}" r="4.8" fill="{RED}" stroke="#fff" stroke-width="1.2"/>',
        ])
    svg.extend([label((left + right) / 2, height - 16, "Difference (Dice points)", size=15, colour=MUTED, anchor="middle"), "</g>", "</svg>"])
    return "\n".join(svg) + "\n"


def main():
    values = json.loads(SOURCE.read_text(encoding="utf-8"))["values"]
    paired = values["paired_vs_medclipseg"]
    sensitivity = values["sensitivity"]
    rows = [
        ("10 unseen targets", paired["mean10"]),
        ("All 14 test sets", paired["mean14"]),
        ("Without CVC-300", sensitivity["without_cvc300_mean9"]),
        ("Without source overlaps", sensitivity["without_copies_mean10"]),
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, compact in (("paired-dice.svg", False), ("paired-dice-compact.svg", True)):
        (OUTPUT / name).write_text(render(rows, compact=compact), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
