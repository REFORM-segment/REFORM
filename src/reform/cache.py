"""Patch cache: each image's patch superset, computed once and shared by every model.

The superset depends only on the image, its id, the segmentator's patch generators, the superset
size and the seed. Per image the cache stores the encoded patches in order, the superpixel label map
sampled on the fusion grid (all that the fusion needs) and the image size, so that prediction and
patch-policy learning skip SLIC and the hierarchical merging.

Known platform dependence: on some CPU types SLIC returns different labels for a few images (in our
runs, the brain-MRI validation set and the BRISC test set on one host type). Patch boxes and
superpixel labels then differ slightly, and so do the fused maps. ``reform cache --check`` prints the
sha256 of every cache file; compare them with ``reference/cache_sha256.json``.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from reform.data import load_rgb, read_split
from reform.patches import grid_labels, superset_patches


def _one(arg):
    path, sid, ps_cfg, spec, seed, g = arg
    img = load_rgb(Path(path))
    h, w = img.shape[:2]
    ps = superset_patches(img, sid, ps_cfg, spec, seed)
    enc = [dict(p.__dict__) for p in ps.encoded()]
    sp = grid_labels(ps.label_maps["superpixel"], h, w, g) if "superpixel" in ps.label_maps else None
    return sid, {"h": h, "w": w, "patches": enc, "sp_grid": sp}


def build_cache(c: dict, out: Path, datasets: list[str], splits: list[str], workers: int = 16) -> None:
    """Write ``<out>/<dataset>_<split>.pkl`` for every dataset and split (existing files are kept)."""
    seg = c["segmentator"]
    ps_cfg, g, seed = seg["patch_selection"], int(seg["grid"]), int(seg["seed"])
    spec = c["policy"]["superset"]
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for ds in datasets:
            for split in splits:
                f = out / f"{ds}_{split}.pkl"
                if f.exists():
                    continue
                try:
                    samples = read_split(ds, split)
                except FileNotFoundError:  # e.g. a target dataset without a validation split
                    continue
                if not samples:
                    continue
                t0 = time.time()
                args = [(str(s.image_path), s.sample_id, ps_cfg, spec, seed, g) for s in samples]
                cache = dict(pool.map(_one, args, chunksize=4))
                tmp = f.with_suffix(".tmp")
                tmp.write_bytes(pickle.dumps(cache, protocol=pickle.HIGHEST_PROTOCOL))
                tmp.rename(f)
                print(json.dumps({"dataset": ds, "split": split, "n": len(cache), "seconds": round(time.time() - t0, 1),
                                  "mb": round(f.stat().st_size / 1e6, 1)}), flush=True)  # fmt: skip


def cache_digest(path: Path) -> str:
    """Content sha256 of one cache file, independent of pickle framing: sorted ids, patch fields and
    superpixel grids."""
    d = pickle.loads(path.read_bytes())
    h = hashlib.sha256()
    for sid in sorted(d):
        e = d[sid]
        h.update(sid.encode())
        h.update(json.dumps([e["h"], e["w"], e["patches"]], sort_keys=True).encode())
        if e["sp_grid"] is not None:
            h.update(e["sp_grid"].tobytes())
    return h.hexdigest()


def load_cache(cache_dir: Path, dataset: str, split: str) -> dict:
    """``{sample_id: {"h", "w", "patches", "sp_grid"}}`` of one dataset split."""
    return pickle.loads((Path(cache_dir) / f"{dataset}_{split}.pkl").read_bytes())
