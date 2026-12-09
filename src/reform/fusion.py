"""Segmentator: error-weighted multi-patch fusion by regularised inverse reconstruction.

For one image, every selected patch j is cut from the original pixels, encoded by the frozen VLM
and decoded by the plug-in into a probability map P_j and a predicted squared-error map E_j
(``Segmentator.encode``). On a g x g fusion grid every cell p covered by patch j receives the vote
P_j(p) with weight

    w_j(p) = pi_j * t_j(p) * r_j(p) / mean_w,

where pi_j is the patch prior (``prior_weights``: side fraction f_j ** gamma, whole-image weight,
optional size-word factor and learned log-weight table), t_j the border taper (linear fall-off
over the outer ``border_taper`` of a patch's interior sides, floor 0.05), and r_j the reliability:
1 (uniform) or 1 / (1 + E_j / tau) with tau the median positive predicted error of the patches in use
(learned). mean_w normalises the weights to mean 1 over all covered cells.

The relevance map h solves

    min_h  sum_j sum_p w_j(p) (h_p - P_j(p))^2 + lambda_g h^T L h
           + lambda_sp sum_s sum_{p in s} (h_p - mean_s h)^2 + eta ||h||^2,

with L the 4-neighbour graph Laplacian with edge weights exp(-||c_p - c_q||^2 / sigma_g^2) on the
image colours in [0, 1], and s the SLIC superpixels sampled on the grid. The normal equations are
solved by Jacobi-preconditioned conjugate gradients starting from the weighted average of the
votes; many settings are solved at once with per-setting stopping (``fuse_dense``). The result is
clamped to [0, 1] and resized to the image by bilinear interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from reform.augment import coords_from_affine, patch_affine, warp


@dataclass
class SegmentatorConfig:
    """Shared segmentator constants (``segmentator`` in ``configs/reform.yaml``)."""

    size: int = 352  # encoder input size S of every patch
    grid: int = 192  # fusion grid g
    seed: int = 0  # seed of the random multi-scale patches (hashed with the image id)
    patch_selection: dict = field(default_factory=dict)  # base generator settings (see reform.patches)
    border_taper: float = 0.08
    sigma_g: float = 0.1
    lambda_sp: float = 0.2
    sp_levels: tuple[str, ...] = ("superpixel",)
    eta: float = 1e-3
    cg_iters: int = 300
    cg_rtol: float = 1e-5
    batch: int = 16  # patches per encoder batch


class Segmentator:
    """Encodes patches with one frozen VLM and one or more plug-ins sharing it.

    ``heads`` maps a name (e.g. ``best``, ``last``) to a :class:`reform.plugin.PlugIn`; all must hold the
    same encoder instance, whose image tower then runs once per patch batch for all heads.
    """

    def __init__(self, heads: dict, cfg: SegmentatorConfig, device: str = "cuda") -> None:
        first = next(iter(heads.values()))
        if len({id(h.enc) for h in heads.values()}) != 1:
            raise ValueError("all heads must share one frozen encoder instance")
        if cfg.size != first.size:
            raise ValueError(f"segmentator size {cfg.size} != plug-in input size {first.size}")
        self.heads = heads
        self.model = first
        self.cfg = cfg
        self.device = device
        self.mean = np.asarray(first.enc.mean, np.float32)
        self.std = np.asarray(first.enc.std, np.float32)

    def patch_tensor(self, img: np.ndarray, p):
        """Raw [0, 1] RGB patch at S x S and its original-image coordinate map."""
        S = self.cfg.size
        h, w = img.shape[:2]
        M = patch_affine(p.bbox, S)
        x = warp(img, M, S).astype(np.float32) / 255.0
        co = coords_from_affine(M, S, w, h)
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(co)

    @torch.no_grad()
    def encode(self, img: np.ndarray, patches, texts: dict) -> dict:
        """Per-patch evidence for every (head, text) pair.

        ``texts`` maps a name to a single-sentence :class:`reform.encoders.TextBatch`. Returns
        ``{(head, text): [[{"mean": P_j, "var": E_j}], ...]}`` with one entry per patch (S x S maps;
        ``var`` is the predicted squared error, zeros without a reliability head).
        """
        out = {(h, t): [[] for _ in patches] for h in self.heads for t in texts}
        mu = torch.tensor(self.mean, device=self.device)[None, :, None, None]
        sd = torch.tensor(self.std, device=self.device)[None, :, None, None]
        cuda = self.device.startswith("cuda")
        enc = self.model.enc
        for i in range(0, len(patches), self.cfg.batch):
            chunk = patches[i : i + self.cfg.batch]
            xs, cs = zip(*[self.patch_tensor(img, p) for p in chunk], strict=True)
            x = (torch.stack(xs).to(self.device) - mu) / sd
            co = torch.stack(cs).to(self.device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                feats = enc.image_feats(x)
                for h, model in self.heads.items():
                    for t, tb in texts.items():
                        o = model.decode(feats, x, co, tb.expand(x.shape[0]))
                        prob = torch.sigmoid(o["logit"].float())[:, 0]
                        var = torch.sigmoid(o["err_logit"].float())[:, 0] if "err_logit" in o else torch.zeros_like(prob)
                        for j in range(prob.shape[0]):
                            out[(h, t)][i + j].append({"mean": prob[j], "var": var[j]})
        return out

    @torch.no_grad()
    def presence(self, head: str, text) -> float:
        """Presence probability of one sentence (``text``: single-sentence TextBatch) under one head."""
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            pz = self.heads[head].presence(text.emb.to(self.device))
        return float(torch.sigmoid(pz.float()).reshape(-1)[0])

    def image_edge_weights(self, img: np.ndarray):
        """Horizontal and vertical edge weights exp(-||dc||^2 / sigma_g^2) of the image on the fusion grid
        (area-resized colours in [0, 1])."""
        g = self.cfg.grid
        f = cv2.resize(img, (g, g), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ft = torch.from_numpy(f).to(self.device)
        wx = torch.exp(-((ft[:, 1:] - ft[:, :-1]) ** 2).sum(-1) / self.cfg.sigma_g**2)
        wy = torch.exp(-((ft[1:] - ft[:-1]) ** 2).sum(-1) / self.cfg.sigma_g**2)
        return wx, wy


def _obs(engine, p, ev: dict, h: int, w: int) -> dict:
    """Patch evidence resampled onto the fusion-grid cells inside the patch, with the border taper.

    Returns the cell offset, the sampled probability (``mean``) and predicted error (``var``), the taper,
    the patch's side fraction and whether it is the whole image ({} if the patch covers no cell)."""
    g = engine.cfg.grid
    x0, y0, x1, y1 = p.bbox
    gx0 = int(np.floor(x0 * g / w + 1e-9))
    gy0 = int(np.floor(y0 * g / h + 1e-9))
    gx1 = int(np.ceil(x1 * g / w - 1e-9))
    gy1 = int(np.ceil(y1 * g / h - 1e-9))
    dev = engine.device
    gx = (torch.arange(gx0, gx1, device=dev) + 0.5) * w / g
    gy = (torch.arange(gy0, gy1, device=dev) + 0.5) * h / g
    inx, iny = (gx >= x0) & (gx < x1), (gy >= y0) & (gy < y1)
    gx, gy = gx[inx], gy[iny]
    cx0 = gx0 + int(torch.nonzero(inx)[0]) if inx.any() else gx0
    cy0 = gy0 + int(torch.nonzero(iny)[0]) if iny.any() else gy0
    if gx.numel() == 0 or gy.numel() == 0:
        return {}
    u = (gx - x0) / (x1 - x0) * 2 - 1
    v = (gy - y0) / (y1 - y0) * 2 - 1
    grid = torch.stack(torch.meshgrid(u, v, indexing="xy"), -1)[None]
    maps = torch.stack([ev["mean"], ev["var"]])[None]
    s = F.grid_sample(maps, grid.float(), mode="bilinear", align_corners=False, padding_mode="border")[0]
    t = engine.cfg.border_taper
    if t > 0:
        one_u, one_v = torch.ones_like(u), torch.ones_like(v)
        left = one_u if x0 <= 0 else (u + 1) / 2
        right = one_u if x1 >= w else (1 - u) / 2
        top = one_v if y0 <= 0 else (v + 1) / 2
        bottom = one_v if y1 >= h else (1 - v) / 2
        au = torch.clamp(torch.minimum(left, right) / t, max=1.0)
        av = torch.clamp(torch.minimum(top, bottom) / t, max=1.0)
        taper = (av[:, None] * au[None, :]).clamp_min(0.05)
    else:
        taper = torch.ones_like(s[0])
    frac = float(np.sqrt((x1 - x0) * (y1 - y0) / float(w * h)))
    return {"y0": cy0, "x0": cx0, "mean": s[0], "var": s[1], "taper": taper, "frac": frac,
            "is_global": (x0, y0, x1, y1) == (0, 0, w, h), "strategy": p.strategy}  # fmt: skip


def _sp_labels(engine, ps, h, w):
    g = engine.cfg.grid
    out = []
    for name in engine.cfg.sp_levels:
        if name in ps.label_maps:
            lm = ps.label_maps[name]
            yi = np.minimum(((np.arange(g) + 0.5) * h / g).astype(int), h - 1)
            xi = np.minimum(((np.arange(g) + 0.5) * w / g).astype(int), w - 1)
            _, inv = np.unique(lm[yi][:, xi], return_inverse=True)
            out.append(torch.from_numpy(inv.reshape(g, g)).long().to(engine.device))
    return out


def to_image(H: torch.Tensor, h: int, w: int) -> np.ndarray:
    """One fused grid map -> original image resolution (OpenCV bilinear)."""
    return cv2.resize(H.float().cpu().numpy().astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def small_maps(Hs: torch.Tensor, h: int, w: int, max_side: int = 256) -> torch.Tensor:
    """[C, g, g] -> [C, hs, ws] at the per-image rule's working size (search proxy)."""
    f = min(1.0, max_side / max(h, w))
    hs, ws = max(1, round(h * f)), max(1, round(w * f))
    return F.interpolate(Hs[:, None].float(), size=(hs, ws), mode="bilinear", align_corners=False)[:, 0]


def ed_masks(small: torch.Tensor) -> torch.Tensor:
    """Per-image expected-Dice masks for a batch of maps [C, hs, ws] (the rule of ``decision.ed_cut``)."""
    C = small.shape[0]
    flat = small.reshape(C, -1)
    q, _ = torch.sort(flat, dim=1, descending=True)
    total = q.sum(1, keepdim=True)
    k = torch.arange(1, q.shape[1] + 1, device=q.device, dtype=torch.float64)[None]
    ed = 2.0 * torch.cumsum(q.double(), 1) / (k + total.double())
    i = ed.argmax(1)
    t = q.gather(1, i[:, None])
    m = flat >= t
    m[total[:, 0] < 1e-6] = False
    return m.view_as(small)


def batch_dsc(masks: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """MedCLIPSeg DSC per map (both empty = 1, GT empty & prediction non-empty = 0)."""
    gs = gt.sum()
    ps = masks.flatten(1).sum(1)
    inter = (masks & gt[None]).flatten(1).sum(1)
    d = 2.0 * inter / (gs + ps).clamp_min(1)
    if int(gs) == 0:
        return (ps == 0).double()
    return d.double()


@torch.no_grad()
def prepare_dense(engine, img: np.ndarray, ps, evs: list[dict], sp_grid: np.ndarray | None = None) -> dict:
    """Per encoded patch j, its grid-level evidence laid out on the full g x g grid:
    A_j = taper * mean, T_j = taper, V_j = predicted error (learned reliability), plus the
    pixel count n_j. ``evs`` follows ``ps.encoded()``. The edge and superpixel terms are
    computed once."""
    h, w = img.shape[:2]
    g, dev = engine.cfg.grid, engine.device
    J = len(evs)
    A = torch.zeros(J, g, g, device=dev)
    T = torch.zeros(J, g, g, device=dev)
    V = torch.zeros(J, g, g, device=dev)
    M = torch.zeros(J, g, g, dtype=torch.bool, device=dev)
    n = torch.zeros(J, device=dev)
    for j, (p, ev) in enumerate(zip(ps.encoded(), evs, strict=True)):
        o = _obs(engine, p, ev, h, w)
        if not o:
            continue
        hh, ww = o["mean"].shape
        sl = (j, slice(o["y0"], o["y0"] + hh), slice(o["x0"], o["x0"] + ww))
        A[sl], T[sl], V[sl], M[sl] = o["taper"] * o["mean"], o["taper"], o["var"], True
        n[j] = hh * ww
    wx, wy = engine.image_edge_weights(img)
    if sp_grid is not None:  # cached superpixel labels on the fusion grid (reform.cache)
        sp = [torch.from_numpy(np.asarray(sp_grid)).long().to(dev)] if "superpixel" in engine.cfg.sp_levels else []
    else:
        sp = _sp_labels(engine, ps, h, w)
    return {"A": A, "T": T, "V": V, "M": M, "n": n, "wx": wx, "wy": wy, "sp": sp, "hw": (h, w)}


@torch.no_grad()
def fuse_dense(engine, prep: dict, W: torch.Tensor, learned: list[bool], lam: list[float]) -> torch.Tensor:
    """Fused [C, g, g] maps. ``W[c, j]`` is patch j's prior weight in configuration c (0 = patch
    not used): patch-size preference, whole-image weight, size-word factor, learned table.
    The reliability is uniform, or 1 / (1 + e / tau) with tau = median of the positive e over
    the patches in use (per distinct patch subset)."""
    Bn, Wd = dense_terms(engine, prep, W, learned)
    return _solve_batch(engine.cfg, Bn, Wd, prep["wx"], prep["wy"], prep["sp"],
                        torch.tensor(lam, device=engine.device)[:, None, None])  # fmt: skip


@torch.no_grad()
def dense_terms(engine, prep: dict, W: torch.Tensor, learned: list[bool]) -> tuple[torch.Tensor, torch.Tensor]:
    """Data terms of the fusion system for C prior-weight rows: the weighted evidence B and the
    weight map W_d ([C, g, g] each). They do not depend on sigma_g, lambda_sp, lambda_g or the
    superpixel labels, so a sweep over those re-solves the system from them without re-encoding."""
    c = engine.cfg
    A, T, V, M, n = prep["A"], prep["T"], prep["V"], prep["M"], prep["n"]
    C, J = W.shape
    g, dev = c.grid, engine.device
    W = W.to(dev).float()
    Bn = torch.zeros(C, g, g, device=dev)
    Wd = torch.zeros(C, g, g, device=dev)
    Af, Tf = A.flatten(1), T.flatten(1)
    used = W > 0
    groups: dict = {}
    for ci in range(C):
        groups.setdefault((bool(learned[ci]), tuple(used[ci].nonzero().flatten().tolist())), []).append(ci)
    for (lrn, idx), cis in groups.items():
        if not idx:
            continue
        ii = torch.tensor(idx, device=dev)
        if lrn:
            allv = V[ii][M[ii]]
            pos = allv[allv > 1e-8]
            tau = float(pos.median()) if pos.numel() else 1.0
            R = (1.0 / (1.0 + V[ii] / (tau + 1e-8))).flatten(1)
        else:
            R = torch.ones(len(idx), g * g, device=dev)
        Wc = W[cis][:, ii]  # [k, |idx|]
        mean_w = ((Wc * (R * Tf[ii]).sum(1)[None]).sum(1) / n[ii].sum()).clamp_min(1e-8)  # [k]
        Bn[cis] = ((Wc @ (R * Af[ii])) / mean_w[:, None]).view(len(cis), g, g)
        Wd[cis] = ((Wc @ (R * Tf[ii])) / mean_w[:, None]).view(len(cis), g, g)
    return Bn, Wd


def edge_weights(img: np.ndarray, grid: int, sigma: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Edge weights of the image graph with an explicit sigma_g (same arithmetic as
    ``Segmentator.image_edge_weights``)."""
    f = cv2.resize(img, (grid, grid), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    ft = torch.from_numpy(f).to(device)
    wx = torch.exp(-((ft[:, 1:] - ft[:, :-1]) ** 2).sum(-1) / sigma**2)
    wy = torch.exp(-((ft[1:] - ft[:-1]) ** 2).sum(-1) / sigma**2)
    return wx, wy


@torch.no_grad()
def solve_settings(c, B: torch.Tensor, Wd: torch.Tensor, lam: torch.Tensor, wx: torch.Tensor, wy: torch.Tensor,
                   sp: torch.Tensor | None, lsp: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """``_solve_batch`` where each of the C systems has its own edge weights (sigma_g), superpixel
    labels and lambda_sp, all in one Jacobi-preconditioned CG loop with per-system stopping.

    B, Wd: [C, g, g] (or [1, g, g], shared); lam, lsp: [C, 1, 1]; wx: [C, g, g-1]; wy: [C, g-1, g];
    sp: [C, g, g] contiguous labels per system (one superpixel level, as ``sp_levels``) or None.
    With the configured sigma_g / lambda_sp / labels in every row this equals ``_solve_batch``."""
    C, g = wx.shape[0], B.shape[-1]
    dev = B.device
    B, Wd = B.expand(C, g, g), Wd.expand(C, g, g)
    if sp is not None:
        idx = sp.reshape(C, -1).long()
        K = int(idx.max()) + 1
        cnt = torch.zeros(C, K, device=dev).scatter_add_(1, idx, torch.ones(idx.shape, device=dev)).clamp_min(1)

    def lap(x):
        out = torch.zeros_like(x)
        fx = wx * (x[:, :, 1:] - x[:, :, :-1])
        fy = wy * (x[:, 1:] - x[:, :-1])
        out[:, :, :-1] -= fx
        out[:, :, 1:] += fx
        out[:, :-1] -= fy
        out[:, 1:] += fy
        return out

    def sp_op(x):
        m = torch.zeros(C, K, device=dev).scatter_add_(1, idx, x.reshape(C, -1)) / cnt
        return x - m.gather(1, idx).view_as(x)

    def Aop(x):
        r = Wd * x + c.eta * x + lam * lap(x)
        if sp is not None:
            r = r + lsp * sp_op(x)
        return r

    deg = torch.zeros(C, g, g, device=dev)
    deg[:, :, :-1] += wx
    deg[:, :, 1:] += wx
    deg[:, :-1] += wy
    deg[:, 1:] += wy
    diag = Wd + c.eta + lam * deg
    if sp is not None:
        diag = diag + lsp * (1 - 1 / cnt).gather(1, idx).view(C, g, g)
    Minv = 1.0 / diag
    x = torch.where(Wd > 0, B / Wd.clamp_min(1e-8), torch.zeros_like(B))
    r = B - Aop(x)
    z = Minv * r
    p = z.clone()
    rz = (r * z).sum((1, 2))
    bn = B.flatten(1).norm(dim=1).clamp_min(1e-12)
    active = torch.ones(C, dtype=torch.bool, device=dev)
    for _ in range(c.cg_iters):
        Ap = Aop(p)
        alpha = torch.where(active, rz / (p * Ap).sum((1, 2)).clamp_min(1e-30), torch.zeros_like(rz))
        x = x + alpha[:, None, None] * p
        r = r - alpha[:, None, None] * Ap
        active = active & ~(r.flatten(1).norm(dim=1) / bn < c.cg_rtol)
        if not bool(active.any()):
            break
        z = Minv * r
        rz_new = (r * z).sum((1, 2))
        beta = torch.where(active, rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
        p = torch.where(active[:, None, None], z + beta[:, None, None] * p, p)
        rz = torch.where(active, rz_new, rz)
    return x.clamp(0, 1)


def _solve_batch(c, B, Wd, wx, wy, sp, lam):
    C, g = B.shape[0], B.shape[-1]
    dev = B.device
    sp_counts = [torch.bincount(lab.flatten()).float() for lab in sp]

    def lap(x):
        out = torch.zeros_like(x)
        fx = wx * (x[:, :, 1:] - x[:, :, :-1])
        fy = wy * (x[:, 1:] - x[:, :-1])
        out[:, :, :-1] -= fx
        out[:, :, 1:] += fx
        out[:, :-1] -= fy
        out[:, 1:] += fy
        return out

    def sp_op(x):
        out = torch.zeros_like(x)
        flat = x.reshape(C, -1)
        for lab, cnt in zip(sp, sp_counts, strict=True):
            idx = lab.flatten()[None].expand(C, -1)
            m = torch.zeros(C, cnt.numel(), device=dev).scatter_add_(1, idx, flat) / cnt.clamp_min(1)
            out += x - m.gather(1, idx).view_as(x)
        return out

    def Aop(x):
        r = Wd * x + c.eta * x + lam * lap(x)
        if c.lambda_sp > 0 and sp:
            r = r + c.lambda_sp * sp_op(x)
        return r

    deg = torch.zeros(g, g, device=dev)
    deg[:, :-1] += wx
    deg[:, 1:] += wx
    deg[:-1] += wy
    deg[1:] += wy
    diag = Wd + c.eta + lam * deg
    for lab, cnt in zip(sp, sp_counts, strict=True):
        diag = diag + c.lambda_sp * (1 - 1 / cnt.clamp_min(1))[lab]
    Minv = 1.0 / diag
    x = torch.where(Wd > 0, B / Wd.clamp_min(1e-8), torch.zeros_like(B))
    r = B - Aop(x)
    z = Minv * r
    p = z.clone()
    rz = (r * z).sum((1, 2))
    bn = B.flatten(1).norm(dim=1).clamp_min(1e-12)
    active = torch.ones(C, dtype=torch.bool, device=dev)
    for _ in range(c.cg_iters):
        Ap = Aop(p)
        alpha = torch.where(active, rz / (p * Ap).sum((1, 2)).clamp_min(1e-30), torch.zeros_like(rz))
        x = x + alpha[:, None, None] * p
        r = r - alpha[:, None, None] * Ap
        active = active & ~(r.flatten(1).norm(dim=1) / bn < c.cg_rtol)
        if not bool(active.any()):
            break
        z = Minv * r
        rz_new = (r * z).sum((1, 2))
        beta = torch.where(active, rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
        p = torch.where(active[:, None, None], z + beta[:, None, None] * p, p)
        rz = torch.where(active, rz_new, rz)
    return x.clamp(0, 1)


def prior_weights(meta: list[dict], mask: np.ndarray, power: float, global_weight: float,
                  size_fac: np.ndarray | None = None, table: np.ndarray | None = None,
                  cell: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """W row for one configuration: mask * frac**power * global_weight (whole image) * size factor
    * exp(table[cell])."""
    f = np.array([m["frac"] for m in meta])
    g = np.array([global_weight if m["is_global"] else 1.0 for m in meta])
    w = mask.astype(np.float64) * f**power * g
    if size_fac is not None:
        w = w * size_fac
    if table is not None:
        w = w * np.exp(table[cell])
    return w
