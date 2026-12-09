"""Prediction of one plug-in (one VLM and one source) on its source validation set and its test sets.

* Checkpoint: ``best`` (highest source-validation proxy) unless another head is requested.
* Text: validation uses the original sentence T0. Test uses the per-image prompt choice: T1 (the
  source-style rewrite) when the VLM's own text encoder finds it closer to the source training
  sentences than T0 (maximum cosine similarity), else T0. Only the chosen sentence is fused.
* Patches: from the patch cache; only the policy's budget is encoded.
* Fusion: the learned patch policy (``reference/policies/<vlm>/<source>.json`` or a newly learned one).
  Variant ``learned`` uses the policy as learned; ``uniform_rel`` is the same with uniform reliability
  (the reliability ablation).

Output per (variant, dataset, split): ``prob/<stem>.png`` (fused map, uint8 at the original image
resolution) and ``predictions.csv`` (presence, sentence used, similarities, patch count). No reference
mask is read.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from reform.cache import load_cache
from reform.data import TARGETS, load_rgb, read_split
from reform.fusion import fuse_dense, prepare_dense, prior_weights, to_image
from reform.patches import (
    Budget,
    Patch,
    PatchSet,
    budget_mask,
    grid_labels,
    iou_matrix,
    patch_meta,
    size_factor,
    slic_labels,
    table_index,
)
from reform.policy import size_target
from reform.text import parse_clues, render

VARIANTS = ("learned", "uniform_rel")


def save_png(path: Path, prob: np.ndarray) -> None:
    """Probability map -> uint8 PNG (rounded)."""
    cv2.imwrite(str(path), np.round(np.clip(prob, 0, 1) * 255).astype(np.uint8))


def predict(seg, source: str, c: dict, policy: dict, priors: dict, cache_dir: Path, out: Path, *,
            head: str = "best", variants=("learned",), splits=("val", "test"), datasets=None, limit: int = 0,
            sp_segments: int | None = None) -> None:  # fmt: skip
    """Write the fused maps of one plug-in. ``policy`` is the chosen policy spec; ``out`` is the
    member's folder for this source (``<pred>/<member>/<source>``)."""
    fl = c["policy"]
    dev = seg.device
    style = c["text_style"][source]
    budget = Budget(**policy["budget"])
    var = {"learned": (policy["reliability"] == "learned", policy["lambda_g"]), "uniform_rel": (False, policy["lambda_g"])}
    tab = np.array(policy["table"]) if policy.get("table") is not None else None
    out.mkdir(parents=True, exist_ok=True)
    ps_sp = seg.cfg.patch_selection["superpixel"]
    own_sp = sp_segments is not None and int(sp_segments) != int(ps_sp["n_segments"])
    rec = {"policy": policy, "variants": list(variants), "head": head,
           "segmentator": {"sigma_g": seg.cfg.sigma_g, "lambda_sp": seg.cfg.lambda_sp,
                           "sp_segments": int(sp_segments) if sp_segments is not None else int(ps_sp["n_segments"])}}  # fmt: skip
    (out / "policy_used.json").write_text(json.dumps(rec, indent=1))
    tr = sorted({s.text for s in read_split(source, "train")})
    E = torch.cat([seg.model.encode_text(tr[i : i + 64]).emb for i in range(0, len(tr), 64)]).to(dev)
    jobs = ([(source, "val")] if "val" in splits else []) + \
        ([(ds, "test") for ds in [source, *TARGETS[source]]] if "test" in splits else [])  # fmt: skip
    if datasets:
        jobs = [j for j in jobs if j[0] in datasets]
    writer, reader = ThreadPoolExecutor(6), ThreadPoolExecutor(4)
    for ds, split in jobs:
        samples = read_split(ds, split)
        if limit:
            samples = samples[:limit]
        cache = load_cache(cache_dir, ds, split)
        dirs = {v: out / v / f"{ds}_{split}" for v in variants}
        for d in dirs.values():
            (d / "prob").mkdir(parents=True, exist_ok=True)
        rows = {v: [] for v in variants}
        futs, t0 = [], time.time()
        for s, img in zip(samples, reader.map(lambda s: load_rgb(s.image_path), samples), strict=True):
            ti = time.time()
            cc = cache[s.sample_id]
            h_, w_ = img.shape[:2]
            if (h_, w_) != (cc["h"], cc["w"]):
                raise RuntimeError(f"cache size mismatch for {s.sample_id}")
            full = PatchSet(height=h_, width=w_, patches=[Patch(**p) for p in cc["patches"]])
            keep = budget_mask(patch_meta(full, h_, w_), budget, dedupe_iou=1.01, iou=np.zeros((len(cc["patches"]),) * 2))
            sub = PatchSet(height=h_, width=w_, patches=[p for p, k in zip(full.patches, keep, strict=True) if k])
            meta = patch_meta(sub, h_, w_)
            mask = budget_mask(meta, budget, iou=iou_matrix(meta))
            cl = parse_clues(s.text)
            W = prior_weights(meta, mask, policy["scale_power"], policy["global_weight"],
                              size_factor(meta, size_target(fl, priors, cl), fl["size_weight"]["sigma"])
                              if policy["size_weight"] else None, tab, table_index(meta))  # fmt: skip
            texts = {"T0": s.text, "T1": render(cl, style)}
            tb = {t: seg.model.encode_text([texts[t]]).to(dev) for t in texts}
            sims = {t: float((E @ tb[t].emb[0].to(E.dtype)).max()) for t in texts}
            use = "T0" if split == "val" else ("T1" if sims["T1"] > sims["T0"] else "T0")
            ev = seg.encode(img, sub.encoded(), {use: tb[use]})[(head, use)]
            stem = Path(s.mask_name).stem
            sp_grid = cc["sp_grid"]
            if own_sp:  # same SLIC helper and grid sampling as the cached map, other segment count
                sp_grid = grid_labels(slic_labels(img, int(sp_segments), float(ps_sp.get("compactness", 10.0)),
                                                  int(ps_sp.get("work_side", 256))), h_, w_, seg.cfg.grid)  # fmt: skip
            prep = prepare_dense(seg, img, sub, [e[0] for e in ev], sp_grid=sp_grid)
            Wt = torch.tensor(np.stack([W] * len(variants)))
            H = fuse_dense(seg, prep, Wt, [var[v][0] for v in variants], [var[v][1] for v in variants])
            pres = seg.presence(head, tb[use])
            for i, v in enumerate(variants):
                futs.append(writer.submit(save_png, dirs[v] / "prob" / f"{stem}.png", to_image(H[i], h_, w_)))
                rows[v].append({"id": s.sample_id, "image": s.image_name, "mask_name": s.mask_name, "stem": stem,
                                "presence": pres, "h": h_, "w": w_, "text": texts[use], "text_used": use,
                                "sim_T0": sims["T0"], "sim_T1": sims["T1"], "n_patches": int(mask.sum()),
                                "seconds": round(time.time() - ti, 3)})  # fmt: skip
        for f in futs:
            f.result()
        for v, d in dirs.items():
            pd.DataFrame(rows[v]).to_csv(d / "predictions.csv", index=False)
        print(json.dumps({"source": source, "dataset": ds, "split": split, "n": len(samples),
                          "wall_s": round(time.time() - t0, 1)}), flush=True)  # fmt: skip
    writer.shutdown()
    reader.shutdown()
