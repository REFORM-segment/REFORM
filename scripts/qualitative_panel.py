#!/usr/bin/env python
"""Redraw the paper's qualitative figure: for each test set, an image on which REFORM gains most over MedCLIPSeg.

Selection: within each test set, the images with a non-empty reference mask are ranked by REFORM's Dice minus
MedCLIPSeg's (our re-run), ties broken by REFORM's Dice and then by file name. The figure shows rank 1 of every test
set, except for the three test sets whose licences do not clearly permit reproducing their images (UDIAT, BUSUC,
UWaterloo): their columns show the next images of openly licensed sets of the same modality (BUSBRA ranks 2 and 3;
ISIC rank 3, because rank 2 is a lesion that fills the whole frame). No shown image is a copy of a training or
validation image (``reference/duplicate_pairs.csv``). These are best cases by construction.

Inputs: the benchmark data (images, reference masks), the released ensemble maps (``artifacts/predictions``), and
MedCLIPSeg's predicted masks from its re-run (``scripts/medclipseg_rerun``, folder ``outputs_medclipseg``). REFORM's
masks are rebuilt from the maps with the decision layer of ``reference/results/ensemble/decisions.json``. The Dice of
every shown mask is checked against the per-image results in ``reference/``. Needs matplotlib
(``requirements/figures.txt``).

Usage::

    python scripts/qualitative_panel.py --predictions artifacts/predictions \\
        --medclipseg-outputs <work>/MedCLIPSeg/outputs_medclipseg --out results/paper/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reform.data import COLUMNS, SOURCES, TARGETS, data_root, read_split  # noqa: E402
from reform.decision import STR_COLS, make_mask, medclipseg_dsc, read_map  # noqa: E402
from reform.text import parse_clues  # noqa: E402

SHOWN = [("BUSI", 1), ("BUSBRA", 1), ("BUSBRA", 2), ("BUSBRA", 3), ("BUID", 1), ("Kvasir", 1), ("ColonDB", 1),
         ("ClinicDB", 1), ("CVC300", 1), ("BKAI", 1), ("BTMRI", 1), ("BRISC", 1), ("ISIC", 1), ("ISIC", 3)]  # fmt: skip
TITLE = {"Kvasir": "Kvasir-SEG", "ColonDB": "CVC-ColonDB", "ClinicDB": "CVC-ClinicDB", "CVC300": "CVC-300",
         "UWaterlooSkinCancer": "UWaterloo"}  # fmt: skip
SOURCE_OF = {d: s for s in SOURCES for d in [s, *TARGETS[s]]}
MCS_SUB = "seg_results/seed666/MedCLIPSeg_unimedclip_ViT-B-16_Prompt-original"
PRED_RGB, PRED_EDGE, GT_COL = (0, 200, 83), "#00c853", "#ff1744"  # green shaded prediction, red reference outline


def gt_mask(path: Path) -> np.ndarray:
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 127


def fit(mask: np.ndarray, shape) -> np.ndarray:
    if mask.shape != shape:
        mask = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return mask


def letterbox(img_rgb, gt, pred, side=480):
    h, w = gt.shape
    if img_rgb.shape[:2] != (h, w):
        img_rgb = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_AREA)
    s = side / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    y0, x0 = (side - nh) // 2, (side - nw) // 2

    def place(a, interp, dtype):
        c = np.zeros((side, side) + a.shape[2:], dtype)
        c[y0:y0 + nh, x0:x0 + nw] = cv2.resize(a.astype(dtype), (nw, nh), interpolation=interp)
        return c

    return place(img_rgb, cv2.INTER_AREA, np.uint8), place(gt, cv2.INTER_NEAREST, np.uint8), place(pred, cv2.INTER_NEAREST, np.uint8)


def ranking(ref: Path, root: Path) -> pd.DataFrame:
    """Every test image with a non-empty reference, ranked per test set by REFORM's Dice gain over MedCLIPSeg."""
    e = pd.read_csv(ref / "results/ensemble/per_image_dsc.csv.gz", dtype={"stem": str})
    e = e[e.variant == "full"].set_index(["dataset", "stem"]).dsc
    m = pd.read_csv(ref / "medclipseg_rerun/per_image_dsc.csv", dtype={"stem": str}).set_index(["dataset", "stem"]).dsc
    rows = []
    for ds in COLUMNS:
        for s in read_split(ds, "test", root):
            st = Path(s.mask_name).stem  # results are keyed by the mask's file name
            if not gt_mask(s.mask_path).any():
                continue
            rows.append({"dataset": ds, "stem": st, "image_path": s.image_path, "mask_path": s.mask_path, "image_name": s.image_name, "mask_name": s.mask_name,
                         "dice_medclipseg": float(m.loc[(ds, st)]), "dice_reform": float(e.loc[(ds, st)])})
    df = pd.DataFrame(rows)
    df["margin"] = df.dice_reform - df.dice_medclipseg
    df = df.sort_values(["dataset", "margin", "dice_reform", "stem"], ascending=[True, False, False, True])
    df["rank"] = df.groupby("dataset").cumcount() + 1
    return df


def reform_mask(pred_root: Path, ds: str, stem: str, dec: dict, cfg: dict, priors: dict) -> np.ndarray:
    src = SOURCE_OF[ds]
    d = pred_root / "ensemble" / src / "learned" / f"{ds}_test"
    pv = pd.read_csv(d / "predictions.csv", dtype=STR_COLS).set_index("stem")
    r = pv.loc[stem]
    return make_mask(read_map(d, stem), float(r.presence), parse_clues(r.text), rules=frozenset(dec["keep"]),
                     calib=dec["calib"][src]["used"], sigma=cfg["location_sigma"], min_n=cfg["size_min_n"],
                     presence_cut=cfg["presence_cut"], priors=priors.get(src, {}), alpha=dec["alpha"][src])  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default="artifacts/predictions")
    ap.add_argument("--medclipseg-outputs", required=True, help="outputs_medclipseg folder of the MedCLIPSeg re-run")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--reference", default="reference")
    ap.add_argument("--config", default="configs/reform.yaml")
    ap.add_argument("--out", default="results/paper/figures")
    a = ap.parse_args(argv)
    ref, out = Path(a.reference), Path(a.out)
    root = Path(a.data_root) if a.data_root else data_root()
    out.mkdir(parents=True, exist_ok=True)
    dec = json.loads((ref / "results/ensemble/decisions.json").read_text())
    cfg = yaml.safe_load(Path(a.config).read_text())["decision"]
    priors = json.loads((ref / "size_priors.json").read_text())["priors"]
    dup = pd.read_csv(ref / "duplicate_pairs.csv")
    trainlike = {(r.a_dataset, Path(r.a_file).stem) for r in dup.itertuples() if r.b_split in ("Train", "Val")}

    rank = ranking(ref, root)
    cells, table = [], []
    for ds, k in SHOWN:
        r = rank[(rank.dataset == ds) & (rank["rank"] == k)].iloc[0]
        assert (ds, r.stem) not in trainlike, (ds, r.stem)
        img = cv2.imread(str(r.image_path), cv2.IMREAD_COLOR)[:, :, ::-1]
        g = gt_mask(r.mask_path)
        pm = fit(cv2.imread(str(Path(a.medclipseg_outputs) / ds / MCS_SUB / r.mask_name), cv2.IMREAD_GRAYSCALE) > 127, g.shape)
        rm = fit(reform_mask(Path(a.predictions), ds, r.stem, dec, cfg, priors), g.shape)
        assert abs(medclipseg_dsc(g, pm) - r.dice_medclipseg) < 1e-4, (ds, r.stem, "MedCLIPSeg mask")
        assert abs(medclipseg_dsc(g, rm) - r.dice_reform) < 1e-4, (ds, r.stem, "REFORM mask")
        base, glb, plb = letterbox(img, g, pm)
        _, _, rlb = letterbox(img, g, rm)
        cells.append((ds, r, base, glb, plb, rlb))
        table.append({"dataset": ds, "rank": k, "image": r.image_name, "dice_medclipseg": r.dice_medclipseg, "dice_reform": r.dice_reform})

    W = 0.8 * 433.6 / 72  # printed size: 0.8 x the MIDL text width
    L, R, g_, th, bg, lh = 0.30, 0.01, 0.02, 0.13, 0.05, 0.16
    c = (W - L - R - 6 * g_) / 7
    H = 2 * (th + 2 * c + g_) + bg + lh + 0.02
    fig = plt.figure(figsize=(W, H))

    def cell(ax, base, gt, pred, dice, title=None, ylabel=None):
        im = base.astype(np.float32)
        im[pred > 0] = 0.62 * im[pred > 0] + 0.38 * np.array(PRED_RGB, np.float32)
        ax.imshow(im.clip(0, 255).astype(np.uint8), interpolation="lanczos")
        if pred.any():
            ax.contour(pred, levels=[0.5], colors=PRED_EDGE, linewidths=0.45)
        if gt.any():
            ax.contour(gt, levels=[0.5], colors="white", linewidths=1.3)
            ax.contour(gt, levels=[0.5], colors=GT_COL, linewidths=0.75)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.04, 0.04, f"{dice:.2f}", transform=ax.transAxes, color="white", fontsize=5.5, fontweight="bold", va="bottom",
                ha="left", path_effects=[pe.withStroke(linewidth=1.1, foreground="black")])  # fmt: skip
        if title:
            ax.set_title(title, fontsize=5.8, pad=1.5)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=5.6, fontweight="bold", labelpad=2)

    y = H - 0.01
    for block in (cells[:7], cells[7:]):
        y -= th
        for ri, lab in enumerate(("MedCLIPSeg\nprediction", "REFORM (ours)\nprediction")):
            y -= c
            for ci, (ds, r, base, glb, plb, rlb) in enumerate(block):
                ax = fig.add_axes([(L + ci * (c + g_)) / W, y / H, c / W, c / H])
                title = (TITLE.get(ds, ds) + ("*" if ds in SOURCES else "")) if ri == 0 else None
                cell(ax, base, glb, plb if ri == 0 else rlb, r.dice_medclipseg if ri == 0 else r.dice_reform, title=title,
                     ylabel=lab if ci == 0 else None)  # fmt: skip
            y -= g_
        y -= bg
    h = [Line2D([], [], color=GT_COL, lw=1.1, label="ground truth"),
         Patch(facecolor=np.array(PRED_RGB) / 255, edgecolor=PRED_EDGE, alpha=0.6, label="prediction"),
         Line2D([], [], color="none", label="number: Dice"), Line2D([], [], color="none", label="*: source dataset")]  # fmt: skip
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=5.8, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.6,
               columnspacing=1.8)  # fmt: skip
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_qualitative.{ext}", dpi=600)
    plt.close(fig)
    pd.DataFrame(table).to_csv(out / "fig_qualitative_selection.csv", index=False)
    print(pd.DataFrame(table).to_string(index=False))
    print("wrote", out / "fig_qualitative.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
