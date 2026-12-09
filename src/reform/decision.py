"""Label-free decision layer: from a fused probability map to a mask, and its choices on source
validation data.

Per image, in order (``make_mask``):

1. presence gate: an empty mask if the presence probability is below 0.5;
2. Platt calibration sigmoid(a * logit(p) + b), per source, kept only if it raises the source's
   validation Dice;
3. location rule (optional): p' = p * (1 - alpha + alpha * Z), Z a Gaussian (standard deviation 0.25 of
   the image side) around the zones named in the sentence; alpha per source from a grid;
4. per-image expected-Dice cut: on a copy with long side 256, rank the probabilities q1 >= q2 >= ...
   and keep the k pixels that maximise 2 sum_{i<=k} q_i / (k + sum_i q_i) (RankDice-style, with the
   ratio-of-expectations approximation); under the size rule only cuts whose area lies in the
   [q05, q95] range of the stated size word (source training masks) are allowed;
5. count rule (optional): keep the N connected components with the largest probability mass when
   the sentence states N.

``val_decisions`` makes every choice on source validation maps: calibration and alpha per source,
then each clue rule is kept only if it raises the mean source-validation Dice (equal weight per
source).

Dice follows MedCLIPSeg's ``utils/eval.py`` (commit 31d2220): the prediction is resized to the reference
size (nearest), both empty = 1, reference empty but prediction non-empty = 0, otherwise
2|A n B| / (|A| + |B|) rounded to 4 decimals.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from reform.data import SOURCES, reference_mask
from reform.text import Clues, parse_clues

ZONE_CENTRES = {"top": 1 / 6, "center": 1 / 2, "bottom": 5 / 6, "left": 1 / 6, "right": 5 / 6}
STR_COLS = {"id": str, "image": str, "mask_name": str, "stem": str, "text": str}


def medclipseg_dsc(gt: np.ndarray, pred: np.ndarray) -> float:
    """MedCLIPSeg utils/eval.py (@31d2220): prediction resized to the GT size (nearest),
    both-empty = 1, GT empty & prediction non-empty = 0, rounded to 4 decimals."""
    if pred.shape != gt.shape:
        pred = cv2.resize(pred.astype(np.uint8), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    gs, ps = int(gt.sum()), int(pred.sum())
    if gs == 0 and ps == 0:
        return 1.0
    if gs == 0:
        return 0.0
    return round(2.0 * int((gt & pred).sum()) / (gs + ps), 4)


def small_copy(prob: np.ndarray, max_side: int = 256) -> np.ndarray:
    """Copy of a map with long side <= max_side (area interpolation), on which the cut is searched."""
    h, w = prob.shape
    f = max_side / max(h, w)
    if f >= 1.0:
        return prob.astype(np.float32)
    return cv2.resize(prob.astype(np.float32), (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)


def ed_curve(q_sorted_desc: np.ndarray) -> np.ndarray:
    """Expected Dice 2 sum_{i<=k} q_i / (k + sum q) for every k of a descending-sorted map."""
    total = float(q_sorted_desc.sum())
    k = np.arange(1, q_sorted_desc.size + 1, dtype=np.float64)
    return 2.0 * np.cumsum(q_sorted_desc, dtype=np.float64) / (k + total)


def _candidates(small: np.ndarray):
    """Distinct cuts of the map: for each distinct value t (descending), the area fraction of
    {p >= t} and the expected Dice at that size. Ties cannot be split by a threshold, and maps
    are uint8-quantised, so a size constraint must be searched over these cuts."""
    q = np.sort(small.ravel())[::-1]
    ed = ed_curve(q)
    last = np.flatnonzero(np.r_[q[1:] != q[:-1], True])  # last index of each run of equal values
    return q[last], (last + 1) / q.size, ed[last]


def ed_cut(small: np.ndarray, area_range: tuple[float, float] | None = None) -> tuple[float, float]:
    """(threshold, expected Dice) of the per-image expected-Dice rule.

    With ``area_range`` (fractions of the image), only cuts whose mask area lies inside the range
    are considered. If none does, the cut whose area is closest to the range is used."""
    q = np.sort(small.ravel())[::-1]
    if q.sum() < 1e-6:
        return float("inf"), 0.0
    if area_range is None:
        ed = ed_curve(q)
        i = int(np.argmax(ed))
        return float(q[i]), float(ed[i])
    t, a, e = _candidates(small)
    ok = (t > 0) & (a >= area_range[0]) & (a <= area_range[1])
    if ok.any():
        j = int(np.flatnonzero(ok)[np.argmax(e[ok])])
    else:
        pos = t > 0
        dist = np.where(pos, np.maximum(area_range[0] - a, a - area_range[1]), np.inf)
        j = int(np.argmin(dist))
    return float(t[j]), float(e[j])


def zone_map(zones, h: int, w: int, sigma: float) -> np.ndarray:
    """Location prior Z: maximum of Gaussians (standard deviation sigma of the image side) at the named zones."""
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    z = np.zeros((h, w), np.float32)
    for v, hz in zones:
        dx = (xs - ZONE_CENTRES[hz]) if hz else np.zeros_like(xs)
        dy = (ys - ZONE_CENTRES[v]) if v else np.zeros_like(ys)
        z = np.maximum(z, np.exp(-(dy[:, None] ** 2 + dx[None, :] ** 2) / (2 * sigma**2)))
    return z


def keep_components(mask: np.ndarray, prob: np.ndarray, n: int) -> np.ndarray:
    """Keep the n connected components with the largest probability mass."""
    k, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if k - 1 <= n:
        return mask
    mass = np.bincount(lab.ravel(), weights=prob.ravel(), minlength=k)[1:]
    keep = 1 + np.argsort(-mass, kind="stable")[:n]
    return np.isin(lab, keep)


def area_range_for(clues: Clues, priors: dict, min_n: int) -> tuple[float, float] | None:
    """[q05, q95] area range of the stated size word, or None without a reliable prior."""
    p = priors.get(clues.size) if clues.size else None
    if not p or p["n"] < min_n:
        return None
    return float(p["q05"]), float(p["q95"])


def calibrate(prob: np.ndarray, calib: tuple[float, float] | None) -> np.ndarray:
    """Platt scaling p' = sigmoid(a * logit(p) + b) (identity when ``calib`` is None)."""
    if calib is None:
        return prob
    a, b = calib
    p = np.clip(prob.astype(np.float32), 0.5 / 255, 1 - 0.5 / 255)
    return (1.0 / (1.0 + np.exp(-(a * np.log(p / (1 - p)) + b)))).astype(np.float32)


def make_mask(prob: np.ndarray, presence: float, clues: Clues, rules: frozenset, *,
              alpha: float = 0.0, sigma: float = 0.25, priors: dict | None = None, min_n: int = 10,
              max_side: int = 256, calib=None, presence_cut: float = 0.5) -> np.ndarray:  # fmt: skip
    """The decision layer for one map: presence gate, calibration, location prior (``alpha``),
    expected-Dice cut (size-constrained under the ``size`` rule), count rule. ``rules`` is a subset of
    {"count", "size", "location"}."""
    if presence < presence_cut:
        return np.zeros(prob.shape, bool)
    p = calibrate(prob, calib)
    if "location" in rules and alpha > 0 and clues.zones:
        p = p * (1.0 - alpha + alpha * zone_map(clues.zones, *p.shape, sigma))
    small = small_copy(p, max_side)
    ar = area_range_for(clues, priors or {}, min_n) if "size" in rules else None
    t, _ = ed_cut(small, ar)
    if not np.isfinite(t):
        return np.zeros(prob.shape, bool)
    m = p >= t
    if "count" in rules and clues.count:
        m = keep_components(m, p, int(clues.count))
    return m


def expected_dice_threshold(prob: np.ndarray, max_side: int = 256) -> tuple[float, float]:
    """(threshold, max expected Dice) of the per-image rule. The search runs on a copy
    resized so its longer side is <= ``max_side`` (area interpolation); the threshold is
    then applied to the full-resolution map. Returns (inf, 0) when sum p is ~0."""
    p = np.asarray(prob, np.float32)
    h, w = p.shape
    s = max(h, w) / float(max_side)
    if s > 1:
        p = cv2.resize(p, (max(1, round(w / s)), max(1, round(h / s))), interpolation=cv2.INTER_AREA)
    q = np.sort(p.ravel())[::-1].astype(np.float64)
    total = q.sum()
    if total < 1e-6:
        return float("inf"), 0.0
    k = np.arange(1, q.size + 1, dtype=np.float64)
    ed = 2.0 * np.cumsum(q) / (k + total)
    i = int(np.argmax(ed))
    return float(q[i]), float(ed[i])


def per_image_mask(prob: np.ndarray, max_side: int = 256) -> tuple[np.ndarray, float]:
    """Mask of the per-image expected-Dice rule (used by the training validation proxy)."""
    t, _ = expected_dice_threshold(prob, max_side)
    return (prob >= t) if np.isfinite(t) else np.zeros(prob.shape, bool), t


def fit_platt(items, n_px: int, seed: int):
    """Platt scaling (a, b) fitted on ``n_px`` random pixels per validation image (equal weight per
    image); None if the sampled pixels contain a single class."""
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(seed)
    X, y, w = [], [], []
    for _, p, _, _, g in items:
        idx = rng.choice(p.size, min(n_px, p.size), replace=False)
        pp = np.clip(p.ravel()[idx], 0.5 / 255, 1 - 0.5 / 255)
        X.append(np.log(pp / (1 - pp)))
        y.append(g.ravel()[idx])
        w.append(np.full(idx.size, 1.0 / idx.size))
    X, y, w = np.concatenate(X)[:, None], np.concatenate(y).astype(int), np.concatenate(w)
    if y.min() == y.max():
        return None
    m = LogisticRegression(C=1e6, max_iter=1000).fit(X, y, sample_weight=w)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def read_map(d: Path, stem: str) -> np.ndarray:
    """Stored probability map (uint8 PNG) as float32 in [0, 1]."""
    return cv2.imread(str(d / "prob" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0


def load_items(d: Path, ds: str, split: str):
    """(stem, map, presence, clues, reference mask) for every image of one prediction folder."""
    pv = pd.read_csv(d / "predictions.csv", dtype=STR_COLS)
    return [(r.stem, read_map(d, r.stem), float(r.presence), parse_clues(r.text), reference_mask(ds, split, r.mask_name))
            for r in pv.itertuples()]  # fmt: skip


def mean_dsc(items, **kw) -> float:
    """Mean Dice (%) of the decision layer with settings ``kw`` over ``items``."""
    return 100.0 * float(np.mean([medclipseg_dsc(g, make_mask(p, z, c, **kw)) for _, p, z, c, g in items]))


def val_decisions(root: Path, dec_cfg: dict, priors: dict, folder: str = "learned") -> dict:
    """Every decision-layer choice of one model on its source-validation maps
    (``<root>/<source>/<folder>/<source>_val``), plus the mean source-validation Dice of the full layer."""
    seed = int(dec_cfg["seed"])
    kw0 = {"sigma": dec_cfg["location_sigma"], "min_n": dec_cfg["size_min_n"], "presence_cut": dec_cfg["presence_cut"]}
    dec = {"calib": {}, "alpha": {}, "per_source": {}, "keep": []}
    scores = {"base": [], "count": [], "size": [], "location": []}

    def items(src):
        return load_items(root / src / folder / f"{src}_val", src, "val")

    for src in SOURCES:
        it = items(src)
        pr = priors.get(src, {})
        s_raw = mean_dsc(it, rules=frozenset(), **kw0)
        ab = fit_platt(it, dec_cfg["calibration_pixels_per_image"], seed)
        s_cal = mean_dsc(it, rules=frozenset(), calib=ab, **kw0) if ab else s_raw
        cal = ab if (ab and s_cal > s_raw + 1e-9) else None
        dec["calib"][src] = {"fitted": ab, "used": cal}
        base = {**kw0, "calib": cal, "priors": pr}
        ag = {a: mean_dsc(it, rules=frozenset({"location"}), alpha=a, **base) for a in dec_cfg["location_alpha_grid"]}
        best_a = min(ag, key=lambda a: (-round(ag[a], 6), a))
        dec["alpha"][src] = best_a
        r = {"base": mean_dsc(it, rules=frozenset(), **base), "location": ag[best_a],
             "count": mean_dsc(it, rules=frozenset({"count"}), **base),
             "size": mean_dsc(it, rules=frozenset({"size"}), **base)}  # fmt: skip
        dec["per_source"][src] = {"raw": s_raw, "calibrated": s_cal, "alpha_grid": ag, **{f"rule_{k}": v for k, v in r.items()}}
        for k in scores:
            scores[k].append(r[k])
    m = {k: float(np.mean(v)) for k, v in scores.items()}
    dec["val_mean"] = m
    dec["keep"] = [k for k in ("count", "size", "location") if m[k] > m["base"] + 1e-9]
    full = {src: mean_dsc(items(src), rules=frozenset(dec["keep"]), calib=dec["calib"][src]["used"], alpha=dec["alpha"][src],
                          priors=priors.get(src, {}), **kw0) for src in SOURCES}  # fmt: skip
    dec["val_full"] = {"per_source": full, "mean": float(np.mean(list(full.values())))}
    return dec
