"""Ensemble of plug-ins on different VLMs.

The ensemble's map is the (weighted) mean of the members' maps, its presence the (weighted) mean of
the members' presence probabilities. Each member contributes its own maps: source validation with
T0, test with the member's own per-image prompt choice. The decision layer is then re-derived on the
ensemble's own source-validation maps (``reform evaluate``). The final method uses equal weights.
No reference mask is read.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from reform.data import SOURCES, TARGETS, read_split
from reform.decision import STR_COLS


def _avg(paths: list[Path], w: list[float] | None = None) -> np.ndarray:
    ms = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 for p in paths]
    if len({m.shape for m in ms}) != 1:
        raise RuntimeError(f"map sizes differ: {paths}")
    if w is None:
        return np.mean(ms, axis=0)
    return np.sum([wi * m for wi, m in zip(w, ms, strict=True)], axis=0) / float(sum(w))


def build(pred: Path, members: list[str], out: Path, src: str, ds: str, split: str,
          weights: dict | None = None, folder: str = "learned") -> int:  # fmt: skip
    """Average the members' maps of one (source, dataset, split) into ``<out>/<src>/<folder>/<ds>_<split>``.

    ``weights`` (optional): member -> weight for this source; members with weight 0 are left out and
    maps and presence are weight-normalised averages (equal weights = the plain mean).
    """
    wl = None
    if weights is not None:
        members = [m for m in members if float(weights[m]) > 0]
        wl = [float(weights[m]) for m in members]
    dirs = [pred / m / src / folder / f"{ds}_{split}" for m in members]
    pvs = [pd.read_csv(d / "predictions.csv", dtype=STR_COLS).set_index("stem") for d in dirs]
    stems = list(pvs[0].index)
    for p in pvs[1:]:
        if set(p.index) != set(stems):
            raise RuntimeError(f"members disagree on images: {src} {ds}")
    text = {Path(s.mask_name).stem: s.text for s in read_split(ds, split)}
    od = out / src / folder / f"{ds}_{split}"
    (od / "prob").mkdir(parents=True, exist_ok=True)

    def one(stem):
        m = _avg([d / "prob" / f"{stem}.png" for d in dirs], wl)
        cv2.imwrite(str(od / "prob" / f"{stem}.png"), np.round(np.clip(m, 0, 1) * 255).astype(np.uint8))

    def pres(s):
        v = [float(p.loc[s, "presence"]) for p in pvs]
        return float(np.mean(v)) if wl is None else float(np.dot(wl, v) / sum(wl))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, stems))
    rows = [{"id": pvs[0].loc[s, "id"], "image": pvs[0].loc[s, "image"], "mask_name": pvs[0].loc[s, "mask_name"], "stem": s,
             "presence": pres(s), "h": pvs[0].loc[s, "h"], "w": pvs[0].loc[s, "w"], "text": text[s]} for s in stems]  # fmt: skip
    pd.DataFrame(rows).to_csv(od / "predictions.csv", index=False)
    return len(rows)


def build_ensemble(pred: Path, members: list[str], out: Path, weights: dict | None = None) -> None:
    """Ensemble maps for every source: its validation set and all its test sets.

    ``weights`` (optional): ``{source: {member: weight}}``.
    """
    out.mkdir(parents=True, exist_ok=True)
    (out / "members.json").write_text(json.dumps({"members": members, **({"weights": weights} if weights else {})}, indent=1))
    for src in SOURCES:
        ws = weights[src] if weights else None
        n = build(pred, members, out, src, src, "val", ws)
        print(f"{src} val: {n}", flush=True)
        for ds in [src, *TARGETS[src]]:
            n = build(pred, members, out, src, ds, "test", ws)
            print(f"{src} {ds} test: {n}", flush=True)
