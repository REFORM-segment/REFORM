#!/usr/bin/env python
"""Duplicate images in the benchmark (used by the sensitivity analyses of the paper).

Exact duplicates (sha256 of the decoded RGB pixels) and near duplicates (256-bit difference hash within
12 bits, confirmed by a Pearson correlation >= 0.95 of 64 x 64 greyscale thumbnails) are searched

* between every pair of test sets of the same modality (e.g. CVC-300 vs CVC-ColonDB),
* within each test set, and
* between every test set and the training and validation splits of its modality's source dataset.

No model is run. Output: ``<out>/duplicate_pairs.csv`` (compare with ``reference/duplicate_pairs.csv``) and
``<out>/duplicate_summary.csv``.

    python scripts/find_duplicates.py --out results/duplicates
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reform.data import data_root  # noqa: E402

GROUPS = {
    "breast_us": ("BUSI", ["BUSI", "BUSBRA", "BUSUC", "BUID", "UDIAT"]),
    "polyp": ("Kvasir", ["Kvasir", "ColonDB", "ClinicDB", "CVC300", "BKAI"]),
    "brain_mri": ("BTMRI", ["BTMRI", "BRISC"]),
    "skin": ("ISIC", ["ISIC", "UWaterlooSkinCancer"]),
}

HAMMING_MAX = 12       # of 256 bits
CORR_MIN = 0.95        # 64x64 grayscale Pearson correlation


def load_gray(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("L"), dtype=np.float32)


def dhash(g: np.ndarray) -> np.ndarray:
    im = Image.fromarray(g.astype(np.uint8)).resize((17, 16), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


def thumb(g: np.ndarray) -> np.ndarray:
    t = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((64, 64), Image.BILINEAR), dtype=np.float32).ravel()
    t -= t.mean()
    n = np.linalg.norm(t)
    return t / n if n > 0 else t


def index(dataset: str, split: str) -> list[dict]:
    d = data_root() / dataset / f"{split}_Folder" / "img"
    rows = []
    for p in sorted(d.iterdir()) if d.exists() else []:
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            continue
        g = load_gray(p)
        rgb = np.asarray(Image.open(p).convert("RGB"))
        rows.append({"dataset": dataset, "split": split, "file": p.name,
                     "sha": hashlib.sha256(rgb.tobytes() + str(rgb.shape).encode()).hexdigest(),
                     "dh": dhash(g), "th": thumb(g), "shape": f"{rgb.shape[1]}x{rgb.shape[0]}"})
    return rows


POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compare(a: list[dict], b: list[dict], same: bool) -> list[dict]:
    if not a or not b:
        return []
    A = np.stack([x["dh"] for x in a])
    B = np.stack([x["dh"] for x in b])
    TA = np.stack([x["th"] for x in a])
    TB = np.stack([x["th"] for x in b])
    hits = []
    for i in range(len(a)):
        ham = POP[np.bitwise_xor(A[i][None, :], B)].sum(1)
        cand = np.where(ham <= HAMMING_MAX)[0]
        for j in cand:
            if same and j <= i:
                continue
            corr = float(TA[i] @ TB[j])
            exact = a[i]["sha"] == b[j]["sha"]
            if exact or corr >= CORR_MIN:
                hits.append({"a_dataset": a[i]["dataset"], "a_split": a[i]["split"], "a_file": a[i]["file"],
                             "a_shape": a[i]["shape"], "b_dataset": b[j]["dataset"], "b_split": b[j]["split"],
                             "b_file": b[j]["file"], "b_shape": b[j]["shape"], "hamming": int(ham[j]),
                             "corr64": round(corr, 4), "exact_pixels": exact})
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/duplicates")
    OUT = Path(ap.parse_args().out)
    OUT.mkdir(parents=True, exist_ok=True)
    idx: dict[tuple[str, str], list[dict]] = {}
    for _g, (src, members) in GROUPS.items():
        for d in members:
            idx[(d, "Test")] = index(d, "Test")
        for s in ("Train", "Val"):
            idx[(src, s)] = index(src, s)
    pairs = []
    for _g, (src, members) in GROUPS.items():
        tests = [(d, "Test") for d in members]
        for x, y in combinations(tests, 2):
            pairs.append((x, y, False))
        for x in tests:
            pairs.append((x, x, True))                       # within one test set
            for s in ("Train", "Val"):
                pairs.append((x, (src, s), False))           # test vs source Train / Val
    all_hits = []
    summary = []
    for x, y, same in pairs:
        h = compare(idx[x], idx[y], same)
        all_hits += h
        na = len({r["a_file"] for r in h})
        summary.append({"a": f"{x[0]} {x[1]}", "b": f"{y[0]} {y[1]}", "n_a": len(idx[x]), "n_b": len(idx[y]),
                        "pairs": len(h), "a_images_with_match": na,
                        "exact_pairs": sum(r["exact_pixels"] for r in h)})
    with open(OUT / "duplicate_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_hits[0].keys()) if all_hits else ["none"])
        w.writeheader()
        w.writerows(all_hits)
    with open(OUT / "duplicate_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        if s["pairs"]:
            print(s)


if __name__ == "__main__":
    main()
