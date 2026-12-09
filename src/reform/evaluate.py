"""Evaluation of one model (a single plug-in or the ensemble) on the 14 test sets.

The decision layer is first derived on the model's own source-validation maps
(``decision.val_decisions``). Every test image is then scored with three rows:

* ``none``: presence gate and expected-Dice cut only;
* ``cal``: plus the calibration chosen on validation data;
* ``full``: plus the clue rules kept on validation data (the model's result);

and, where the model recorded its per-image prompt choice, ``picked_T1`` (1 if T1 was used).
Outputs: ``decisions.json``, ``per_image_dsc.csv.gz`` (one row per image and row) and ``table.csv``/``table.md``
(mean Dice in % per test set, mean over the 10 targets and over all 14 sets).
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from reform.data import COLUMNS, SOURCES, TARGETS, reference_mask
from reform.decision import STR_COLS, make_mask, medclipseg_dsc, read_map, val_decisions
from reform.text import parse_clues


def _task(args):
    root, src, ds, folder, kwmap = args
    d = root / src / folder / f"{ds}_test"
    pv = pd.read_csv(d / "predictions.csv", dtype=STR_COLS)
    out = []
    for r in pv.itertuples():
        g, p = reference_mask(ds, "test", r.mask_name), read_map(d, r.stem)
        clues = parse_clues(r.text)  # wording-independent: the same for T0 and T1
        for name, kw in kwmap.items():
            out.append((ds, name, r.stem, medclipseg_dsc(g, make_mask(p, float(r.presence), clues, **kw))))
        if "text_used" in pv.columns:
            out.append((ds, "picked_T1", r.stem, float(r.text_used == "T1")))
    return out


def summary_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Mean Dice (%) per (row, dataset) with the two benchmark means."""
    tab = (df.groupby(["variant", "dataset"])["dsc"].mean() * 100).unstack("dataset")
    tab = tab.reindex(columns=[c for c in COLUMNS if c in tab.columns])
    targets = [c for c in tab.columns if c not in SOURCES]
    tab["mean10"] = tab[targets].mean(axis=1)
    tab["mean14"] = tab[[c for c in COLUMNS if c in tab.columns]].mean(axis=1)
    return tab


def evaluate(root: Path, out: Path, dec_cfg: dict, priors: dict, folder: str = "learned", workers: int = 8,
             name: str = "") -> dict:  # fmt: skip
    """Decide on validation data, score every test image, write the outputs. ``root`` is the model's
    prediction folder (``<pred>/<member>`` or ``<ensemble>``)."""
    out.mkdir(parents=True, exist_ok=True)
    d = val_decisions(root, dec_cfg, priors, folder)
    print(json.dumps({k: d[k] for k in ("keep", "alpha", "val_mean", "val_full")}), flush=True)
    (out / "decisions.json").write_text(json.dumps(d, indent=1, default=str))
    tasks = []
    for src in SOURCES:
        k0 = {"sigma": dec_cfg["location_sigma"], "min_n": dec_cfg["size_min_n"], "presence_cut": dec_cfg["presence_cut"],
              "priors": priors.get(src, {}), "alpha": d["alpha"][src]}  # fmt: skip
        cal = d["calib"][src]["used"]
        kwmap = {"none": {**k0, "rules": frozenset()}, "cal": {**k0, "rules": frozenset(), "calib": cal},
                 "full": {**k0, "rules": frozenset(d["keep"]), "calib": cal}}  # fmt: skip
        tasks += [(root, src, ds, folder, kwmap) for ds in [src, *TARGETS[src]]]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for res in pool.map(_task, tasks):
            rows += [{"dataset": ds, "variant": nm, "stem": st, "dsc": v} for ds, nm, st, v in res]
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image_dsc.csv.gz", index=False)
    tab = summary_rows(df)
    tab.to_csv(out / "table.csv")
    lines = [f"# {name or root.name}: Dice (%) on the test sets (model result = row `full`)", "",
             "| row | " + " | ".join(tab.columns) + " |", "|" + "---|" * (len(tab.columns) + 1)]  # fmt: skip
    for variant, r in tab.iterrows():
        lines.append(f"| {variant} | " + " | ".join(f"{float(v):.2f}" for v in r.values) + " |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return d
