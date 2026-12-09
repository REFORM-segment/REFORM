"""Patch policy per (VLM, source): which patches to encode and how to weight them, learned on SOURCE
validation data only.

A deterministic subsample of the source validation set (at most ``policy.max_images``) is split into
a FIT half (even positions) and a CHECK half (odd positions). Each image's patch superset is encoded
once; the evidence is kept in compact form on the CPU. Then, for each plug-in head:

1. Budget: every (grid, random, hierarchical, superpixel) budget of ``policy.budgets`` (180) with the
   reference weighting, scored on FIT; ties go to the cheaper budget. All budgets are also scored on
   CHECK (the accuracy-versus-patches curve, with the measured encoding time per patch).
2. Weighting on the chosen budget: patch-size exponent gamma, size-word factor on/off, lambda_g,
   whole-image weight and reliability (uniform or learned), scored on FIT.
3. Learned weight table: one log-weight per (patch type x scale bin) cell, by random search around
   the step-2 optimum, scored on FIT.
4. The final choice is made on CHECK among: the fixed default policy, the step-1 reference, the
   step-2 optimum and the step-3 table; ties go to the earlier (simpler) candidate.

Every score is the mean Dice of the per-image expected-Dice mask at the decision layer's working size
(long side 256) with the presence gate at 0.5. Only source-validation masks are read.
"""

from __future__ import annotations

import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from reform.data import load_rgb, read_split, reference_mask
from reform.fusion import batch_dsc, ed_masks, fuse_dense, prepare_dense, prior_weights, small_maps
from reform.patches import (
    Budget,
    Patch,
    PatchSet,
    budget_mask,
    iou_matrix,
    patch_meta,
    size_factor,
    superset_patches,
    table_index,
)
from reform.text import parse_clues

CANDIDATES = ("default", "budget", "weighting", "table")


def _prepare(arg):
    path, sample_id, ps_cfg, spec, seed = arg
    img = load_rgb(Path(path))
    return img, superset_patches(img, sample_id, ps_cfg, spec, seed)


class _CachedSet(PatchSet):
    """Superset rebuilt from the patch cache; carries the superpixel labels on the fusion grid."""

    sp_grid = None


def _from_cache(cc: dict):
    ps = _CachedSet(height=cc["h"], width=cc["w"], patches=[Patch(**p) for p in cc["patches"]])
    ps.sp_grid = cc["sp_grid"]
    return ps


def pack(prep: dict) -> dict:
    """Dense evidence -> compact CPU form (bounding rectangle of each patch's support, fp16)."""
    out = {"hw": prep["hw"], "wx": prep["wx"].cpu(), "wy": prep["wy"].cpu(), "sp": [s.cpu() for s in prep["sp"]],
           "n": prep["n"].cpu(), "rects": []}  # fmt: skip
    M = prep["M"]
    for j in range(M.shape[0]):
        ys, xs = torch.nonzero(M[j].any(1)).flatten(), torch.nonzero(M[j].any(0)).flatten()
        if ys.numel() == 0:
            out["rects"].append(None)
            continue
        y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
        out["rects"].append((y0, x0, torch.stack([prep[k][j, y0:y1, x0:x1] for k in ("A", "T", "V")]).half().cpu(),
                             M[j, y0:y1, x0:x1].cpu()))  # fmt: skip
    return out


def unpack(pk: dict, g: int, dev) -> dict:
    """Inverse of :func:`pack` (on ``dev``)."""
    J = len(pk["rects"])
    d = {k: torch.zeros(J, g, g, device=dev) for k in ("A", "T", "V")}
    d["M"] = torch.zeros(J, g, g, dtype=torch.bool, device=dev)
    for j, r in enumerate(pk["rects"]):
        if r is None:
            continue
        y0, x0, atv, m = r
        hh, ww = m.shape
        for i, k in enumerate(("A", "T", "V")):
            d[k][j, y0 : y0 + hh, x0 : x0 + ww] = atv[i].float().to(dev)
        d["M"][j, y0 : y0 + hh, x0 : x0 + ww] = m.to(dev)
    return {**d, "n": pk["n"].to(dev), "wx": pk["wx"].to(dev), "wy": pk["wy"].to(dev),
            "sp": [s.to(dev) for s in pk["sp"]], "hw": pk["hw"]}  # fmt: skip


def score(seg, items, cfgs, dev) -> np.ndarray:
    """Mean Dice (%) of each configuration over ``items``; a configuration is
    (learned reliability, lambda_g, function item -> prior-weight row)."""
    tot = torch.zeros(len(cfgs), dtype=torch.float64, device=dev)
    for it in items:
        prep = unpack(it["pk"], seg.cfg.grid, dev)
        W = torch.tensor(np.stack([f(it) for _, _, f in cfgs]))
        H = fuse_dense(seg, prep, W, [c[0] for c in cfgs], [c[1] for c in cfgs])
        sm = small_maps(H, *it["hw"])
        m = ed_masks(sm)
        if it["presence"] < 0.5:
            m = torch.zeros_like(m)
        g_s = torch.from_numpy(cv2.resize(it["gt"].astype(np.uint8), (sm.shape[2], sm.shape[1]),
                                          interpolation=cv2.INTER_NEAREST) > 0).to(dev)  # fmt: skip
        tot += batch_dsc(m, g_s)
    return (100.0 * tot / max(1, len(items))).cpu().numpy()


def size_target(fl: dict, priors: dict, clues) -> float | None:
    """Target side fraction of the size-word factor: k * sqrt(median area of the stated size word),
    clipped to [min_frac, 1]; None without a size word or with fewer than ``min_n`` training masks."""
    pz = priors.get(clues.size) if clues.size else None
    sw = fl["size_weight"]
    return float(np.clip(sw["k"] * np.sqrt(pz["q50"]), sw["min_frac"], 1.0)) if (pz and pz["n"] >= sw["min_n"]) else None


def learn_policy(seg, source: str, c: dict, priors: dict, cache: dict | None = None, *, min_patches: float = 0.0,
                 max_patches: float = float("inf"), exclude_default: bool = False, limit: int = 0,
                 cpu_workers: int = 8) -> dict:  # fmt: skip
    """Learn the patch policy of every head of ``seg`` for one source. Returns the record that
    ``reform predict`` reads (``heads[<head>]["chosen"]``) with all candidates and scores."""
    fl = c["policy"]
    dev = seg.device
    rng = np.random.default_rng(int(fl["seed"]))
    samples = read_split(source, "val")
    if len(samples) > fl["max_images"]:
        idx = np.sort(np.random.default_rng(int(fl["seed"])).choice(len(samples), fl["max_images"], replace=False))
        samples = [samples[i] for i in idx]
    if limit:
        samples = samples[:limit]
    if cache is not None:
        it_ = ((load_rgb(s.image_path), _from_cache(cache[s.sample_id])) for s in samples)
    else:
        pool = ProcessPoolExecutor(cpu_workers) if cpu_workers else None
        args = [(str(s.image_path), s.sample_id, seg.cfg.patch_selection, fl["superset"], seg.cfg.seed) for s in samples]
        it_ = pool.map(_prepare, args, chunksize=2) if pool else map(_prepare, args)
    items = {h: [] for h in seg.heads}
    t0, n_patches, t_enc = time.time(), 0, 0.0
    for k, (s, (img, ps)) in enumerate(zip(samples, it_, strict=True)):
        h_, w_ = img.shape[:2]
        gt = reference_mask(source, "val", s.mask_name)
        tb = seg.model.encode_text([s.text]).to(dev)
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        te = time.time()
        evm = seg.encode(img, ps.encoded(), {"T0": tb})
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        t_enc += time.time() - te
        meta = patch_meta(ps, h_, w_)
        iou, masks = iou_matrix(meta), {}  # shared by all heads
        n_patches += len(meta)
        sf = size_factor(meta, size_target(fl, priors, parse_clues(s.text)), fl["size_weight"]["sigma"])
        for hname in seg.heads:
            prep = prepare_dense(seg, img, ps, [e[0] for e in evm[(hname, "T0")]], sp_grid=getattr(ps, "sp_grid", None))
            pres = seg.presence(hname, tb)
            items[hname].append({"pk": pack(prep), "hw": (h_, w_), "gt": gt, "presence": pres, "meta": meta,
                                 "sf": sf, "cell": table_index(meta), "half": k % 2, "iou": iou, "masks": masks})  # fmt: skip
    t_per_patch = t_enc / max(1, n_patches)
    ref = fl["reference"]
    budgets = [Budget(g, r, hh, sp) for g, r, hh, sp in
               itertools.product(*[fl["budgets"][k] for k in ("grid", "random", "hier", "superpixel")])]  # fmt: skip
    dflt = fl["default"]
    default_b = Budget(**dflt["budget"])
    out = {"source": source, "n_images": len(samples), "seconds_encode": round(t_enc, 1),
           "encode_s_per_patch": t_per_patch, "heads": {}}  # fmt: skip

    def bmask(it, b: Budget):
        if b not in it["masks"]:
            it["masks"][b] = budget_mask(it["meta"], b, iou=it["iou"])
        return it["masks"][b]

    def cfg_row(b: Budget, power, gw, size_on, table=None):
        def f(it):
            return prior_weights(it["meta"], bmask(it, b), power, gw, it["sf"] if size_on else None, table, it["cell"])
        return f

    for hname in seg.heads:
        fit = [x for x in items[hname] if x["half"] == 0]
        chk = [x for x in items[hname] if x["half"] == 1]
        # 1. budget
        c1 = [(ref["reliability"] == "learned", ref["lambda_g"], cfg_row(b, ref["scale_power"], ref["global_weight"], False))
              for b in budgets]  # fmt: skip
        s_fit, s_chk = score(seg, fit, c1, dev), score(seg, chk, c1, dev)
        npatch = [float(np.mean([bmask(x, b).sum() for x in items[hname]])) for b in budgets]
        allowed = [i for i in range(len(budgets)) if min_patches <= npatch[i] <= max_patches]
        if not allowed:
            raise RuntimeError(f"no budget with {min_patches} <= mean patches <= {max_patches}")
        b_i = min(allowed, key=lambda i: (-round(float(s_fit[i]), 4), npatch[i]))
        bstar = budgets[b_i]
        curve = [{"budget": b.to_dict(), "mean_patches": nc, "fit": float(sf_), "check": float(sc_),
                  "encode_s_per_image": nc * t_per_patch}
                 for b, nc, sf_, sc_ in zip(budgets, npatch, s_fit, s_chk, strict=True)]  # fmt: skip
        # 2. weighting
        w = fl["weighting"]
        grid2 = list(itertools.product(w["scale_power"], w["size_weight"], w["lambda_g"], w["global_weight"], w["reliability"]))
        c2 = [(rel == "learned", lg, cfg_row(bstar, pw, gw, so)) for pw, so, lg, gw, rel in grid2]
        s2 = score(seg, fit, c2, dev)
        i2 = int(np.argmax(np.round(s2, 4)))
        pw2, so2, lg2, gw2, rel2 = grid2[i2]
        # 3. learned table (random search around the step-2 optimum; the table starts at 0 = step-2 optimum)
        L = fl["table"]
        n_cells = 4 * 5
        best_t, best_s = np.zeros(n_cells), float(s2[i2])
        for rd in range(int(L["rounds"])):
            sig = float(L["sigma"]) * (float(L["decay"]) ** rd)
            cand = [best_t + rng.normal(0, sig, n_cells) for _ in range(int(L["candidates"]))]
            sc = score(seg, fit, [(rel2 == "learned", lg2, cfg_row(bstar, pw2, gw2, so2, t)) for t in cand], dev)
            j = int(np.argmax(sc))
            if sc[j] > best_s + 1e-6:
                best_t, best_s = cand[j], float(sc[j])
        # 4. final choice on CHECK
        finals = {
            **({} if exclude_default else {"default": (dflt["reliability"] == "learned", dflt["lambda_g"],
                                                       cfg_row(default_b, dflt["scale_power"], dflt["global_weight"], False))}),
            "budget": c1[b_i],
            "weighting": c2[i2],
            "table": (rel2 == "learned", lg2, cfg_row(bstar, pw2, gw2, so2, best_t)),
        }  # fmt: skip
        sf_chk = score(seg, chk, list(finals.values()), dev)
        names = list(finals)
        k_best = max(range(len(names)), key=lambda i: (round(float(sf_chk[i]), 4), -i))
        spec = {"default": {"budget": default_b.to_dict(), **{k: dflt[k] for k in ("reliability", "lambda_g", "global_weight", "scale_power")},
                            "size_weight": False, "table": None},
                "budget": {"budget": bstar.to_dict(), **{k: ref[k] for k in ("reliability", "lambda_g", "global_weight", "scale_power")},
                           "size_weight": False, "table": None},
                "weighting": {"budget": bstar.to_dict(), "reliability": rel2, "lambda_g": lg2, "global_weight": gw2,
                              "scale_power": pw2, "size_weight": bool(so2), "table": None},
                "table": {"budget": bstar.to_dict(), "reliability": rel2, "lambda_g": lg2, "global_weight": gw2,
                          "scale_power": pw2, "size_weight": bool(so2), "table": best_t.tolist()}}  # fmt: skip
        out["heads"][hname] = {
            "chosen_name": names[k_best], "chosen": spec[names[k_best]], "candidates": spec,
            "check_scores": {n: float(v) for n, v in zip(names, sf_chk, strict=True)},
            "fit_scores": {"budget": float(s_fit[b_i]), "weighting": float(s2[i2]), "table": best_s},
            "budget_curve": curve,
            "weighting_scores": [{"scale_power": pw, "size_weight": bool(so), "lambda_g": lg, "global_weight": gw,
                                  "reliability": rel, "fit": float(v)}
                                 for (pw, so, lg, gw, rel), v in zip(grid2, s2, strict=True)],
        }  # fmt: skip
        print(json.dumps({"head": hname, "chosen": names[k_best], "check": out["heads"][hname]["check_scores"],
                          "budget": bstar.name, "weighting": [pw2, so2, lg2, gw2, rel2]}), flush=True)  # fmt: skip
    out["seconds"] = round(time.time() - t0, 1)
    out["constraint"] = {"min_patches": min_patches, "max_patches": None if np.isinf(max_patches) else max_patches,
                         "exclude_default": exclude_default}  # fmt: skip
    return out
