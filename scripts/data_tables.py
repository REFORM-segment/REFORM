#!/usr/bin/env python
"""Regenerate the benchmark tables of the paper's data appendix from the benchmark data, and check them.

* Datasets table: test images, test images with an empty reference mask, train / validation images of the
  source datasets, and the median long side (pixels) over all training images of each dataset.
* Clue table: share (%) of each dataset's training sentences that state a location, size, count, shape or colour,
  as found by REFORM's sentence parser (``reform.text.parse_clues``). Only the training sentences are read; no
  mask and no test sentence.

Needs the benchmark data (``scripts/download_data.py``; ``REFORM_DATA_ROOT``). With ``--check``, the values are
compared with ``data_values`` in ``reference/expected_numbers.json``.

Usage::

    python scripts/data_tables.py --out results/paper --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reform.data import COLUMNS, SOURCES, SPLIT_DIRS, data_root, load_mask, prompt_file, read_split  # noqa: E402
from reform.text import parse_clues  # noqa: E402

TARGET_GROUPS = {"BUSI": ["BUSBRA", "BUSUC", "BUID", "UDIAT"], "Kvasir": ["ColonDB", "ClinicDB", "CVC300", "BKAI"],
                 "ISIC": ["UWaterlooSkinCancer"], "BTMRI": ["BRISC"]}  # fmt: skip
CLUES = {"location": lambda c: bool(c.zones), "size": lambda c: c.size is not None, "count": lambda c: c.count is not None,
         "shape": lambda c: c.shape is not None, "colour": lambda c: c.colour is not None}  # fmt: skip


def train_sentences(dataset: str, root: Path) -> list[str]:
    """Every sentence of the training spreadsheet (a few target datasets list images that are not distributed)."""
    df = pd.read_excel(prompt_file(dataset, "train", root))
    return [" ".join(str(t).split()) for t in df["Description"]]


def median_long_side(dataset: str, root: Path) -> int:
    """Median over all distributed training images of max(height, width)."""
    files = sorted((root / dataset / SPLIT_DIRS["train"] / "img").iterdir())
    return int(np.median([max(Image.open(f).size) for f in files]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="benchmark root (default: REFORM_DATA_ROOT)")
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--reference", default="reference")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.data_root) if a.data_root else data_root()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    datasets, clues = {}, {}
    for d in COLUMNS:
        test = read_split(d, "test", root)
        empty = sum(int(not (load_mask(s.mask_path) > 0).any()) for s in test)
        row = {"test_images": len(test), "empty_test_masks": empty, "median_long_side_px": median_long_side(d, root)}
        if d in SOURCES:
            row["train_images"] = len(read_split(d, "train", root))
            row["val_images"] = len(read_split(d, "val", root))
        datasets[d] = row
        parsed = [parse_clues(t) for t in train_sentences(d, root)]
        clues[d] = {k: int(round(100 * np.mean([f(c) for c in parsed]))) for k, f in CLUES.items()}
        print(d, row, clues[d], flush=True)
    N = {"datasets": datasets, "total_test_images": sum(r["test_images"] for r in datasets.values()), "clue_share_pct": clues}
    (out / "data_tables.json").write_text(json.dumps(N, indent=1))

    md = ["## Datasets", "", "| dataset | test | empty test masks | train / val | median long side (px) |", "|---|---|---|---|---|"]
    for d, r in datasets.items():
        tv = f"{r['train_images']} / {r['val_images']}" if d in SOURCES else "-"
        md.append(f"| {d} | {r['test_images']} | {r['empty_test_masks']} | {tv} | {r['median_long_side_px']} |")
    md += ["", f"Total test images: {N['total_test_images']}", "", "## Share of training sentences stating each clue (%)", "",
           "| dataset (role) | " + " | ".join(CLUES) + " |", "|---|" + "---|" * len(CLUES)]
    for s, tg in TARGET_GROUPS.items():
        md.append(f"| {s} (source) | " + " | ".join(str(clues[s][k]) for k in CLUES) + " |")
        rng = {k: sorted({clues[t][k] for t in tg}) for k in CLUES}
        md.append(f"| {', '.join(tg)} (targets) | " + " | ".join(
            str(v[0]) if len(v) == 1 else f"{v[0]}-{v[-1]}" for v in rng.values()) + " |")
    (out / "data_tables.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'data_tables.json'} and {out / 'data_tables.md'}")

    if a.check:
        exp = json.loads((Path(a.reference) / "expected_numbers.json").read_text())["data_values"]
        bad = []
        for k, v in exp["datasets"].items():
            for f, e in v.items():
                if datasets[k].get(f) != e:
                    bad.append((f"datasets/{k}/{f}", e, datasets[k].get(f)))
        for k, v in exp["clue_share_pct"].items():
            for f, e in v.items():
                if clues[k][f] != e:
                    bad.append((f"clue_share_pct/{k}/{f}", e, clues[k][f]))
        if exp["total_test_images"] != N["total_test_images"]:
            bad.append(("total_test_images", exp["total_test_images"], N["total_test_images"]))
        n = 1 + sum(len(v) for v in exp["datasets"].values()) + sum(len(v) for v in exp["clue_share_pct"].values())
        for p, e, g in bad:
            print(f"MISMATCH {p}: expected {e!r}, computed {g!r}")
        print(f"checked {n} data values: {n - len(bad)} match, {len(bad)} differ")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
