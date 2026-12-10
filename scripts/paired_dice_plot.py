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
OUTPUT = ROOT / "docs" / "assets" / "evidence" / "paired-dice.svg"
WIDTH, HEIGHT = 560, 401
LEFT, RIGHT = 261, 529
MINIMUM, MAXIMUM = -3, 3
INK, MUTED, RED, ORANGE = "#2b1d21", "#655154", "#ac193d", "#a64517"


def x(value):
    return LEFT + (value - MINIMUM) / (MAXIMUM - MINIMUM) * (RIGHT - LEFT)


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def label(px, py, value, *, size=15, colour=INK, weight=400, anchor="start"):
    return (f'<text x="{px:.2f}" y="{py}" fill="{colour}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')


def line(x1, y1, x2, y2, colour, width=1, *, dotted=False):
    dash = ' stroke-dasharray="4 4"' if dotted else ""
    return (f'<path d="M{x1:.2f} {y1}L{x2:.2f} {y2}" fill="none" stroke="{colour}" '
            f'stroke-width="{width}"{dash}/>')


def main():
    values = json.loads(SOURCE.read_text(encoding="utf-8"))["values"]
    paired = values["paired_vs_medclipseg"]
    sensitivity = values["sensitivity"]
    rows = [
        ("10 unseen targets", paired["mean10"], 123),
        ("All 14 test sets", paired["mean14"], 177),
        ("Without CVC-300", sensitivity["without_cvc300_mean9"], 249),
        ("Without source overlaps", sensitivity["without_copies_mean10"], 303),
    ]
    description = ". ".join(
        f"{name}, {signed(row['diff'])}, 90% CI {signed(row['ci90'][0])} to {signed(row['ci90'][1])}"
        for name, row, _ in rows
    )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title description">',
        '<title id="title">Paired Dice differences on the MedCLIPSeg benchmark</title>',
        f'<desc id="description">{escape(description)}. The post hoc margin is minus two Dice points.</desc>',
        '<rect width="560" height="401" fill="#fff"/>',
        "<g font-family=\"system-ui, 'Segoe UI', Arial, sans-serif\">",
        label(23, 35, "Paired Dice differences", size=25, weight=680),
        label(23, 61, "REFORM minus MedCLIPSeg re-run · 90% confidence intervals", size=15, colour=MUTED),
        label(x(-2), 91, "−2 margin", size=13, colour=ORANGE, anchor="middle"),
        label(x(0), 91, "No difference", size=13, colour=MUTED, anchor="middle"),
        line(23, 212, RIGHT, 212, "#e7d8d6"),
        line(x(-2), 100, x(-2), 327, ORANGE, 1.4, dotted=True),
        line(x(0), 100, x(0), 327, "#998184", 1.4),
        line(LEFT, 327, RIGHT, 327, "#998184"),
    ]
    for tick in range(MINIMUM, MAXIMUM + 1):
        px = x(tick)
        svg.append(line(px, 327, px, 332, "#998184"))
        formatted = "0" if tick == 0 else f"{tick:+d}".replace("-", "−")
        svg.append(label(px, 351, formatted, size=14, colour=MUTED, anchor="middle"))
    for name, row, py in rows:
        lo, hi = row["ci90"]
        estimate = row["diff"]
        if not MINIMUM <= lo <= estimate <= hi <= MAXIMUM:
            raise ValueError(f"Plot range does not cover {name}: {row}")
        svg.extend([
            label(23, py - 4, name, size=17, weight=650),
            label(23, py + 16, f"{signed(estimate)}  [{signed(lo)}, {signed(hi)}]", size=15, colour=MUTED),
            line(x(lo), py, x(hi), py, RED, 2.4),
            line(x(lo), py - 5, x(lo), py + 5, RED, 1.5),
            line(x(hi), py - 5, x(hi), py + 5, RED, 1.5),
            f'<circle cx="{x(estimate):.2f}" cy="{py}" r="4.8" fill="{RED}" stroke="#fff" stroke-width="1.2"/>',
        ])
    svg.extend([label((LEFT + RIGHT) / 2, 378, "Difference (Dice points)", size=15, colour=MUTED, anchor="middle"), "</g>", "</svg>"])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(svg) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
