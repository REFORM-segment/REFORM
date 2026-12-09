"""Patches: which image regions are re-encoded by the frozen VLM.

Generators (all ground-truth free, deterministic per image; coordinates are original-image pixels,
half-open boxes [x0, x1) x [y0, y1)):

1. ``fixed_grid``: n x n tilings (n = 1 is the whole image), tiles enlarged by an overlap fraction;
2. ``stochastic_multiscale``: square boxes with log-uniform side and uniform position, seeded by a
   hash of the image id;
3. ``superpixel``: boxes around SLIC superpixels (computed on a copy with long side 256);
4. ``hierarchical_superpixel``: superpixels merged greedily on the region-adjacency graph
   (size-aware, Ward-like colour cost) into two coarser levels, with a box around each region.

``superset_patches`` builds, per image, the superset of every patch that any patch budget can use:
grids 1x1 to 4x4, the first 64 random boxes, both hierarchical levels, and an evenly spaced
subsample of up to 64 superpixel boxes. ``budget_mask`` selects one budget's patches from the
superset and drops near-duplicates (IoU >= 0.8 with an earlier kept patch, in list order).
``patch_meta``, ``size_factor`` and ``table_index`` describe the patches for the patch prior
(``fusion.prior_weights``).
"""

from __future__ import annotations

import hashlib
import heapq
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

BBox = tuple[int, int, int, int]

STRATEGIES = (
    "fixed_grid",
    "stochastic_multiscale",
    "superpixel",
    "hierarchical_superpixel",
)


@dataclass(frozen=True)
class Patch:
    """One patch: a half-open box in original-image pixels, its generator and whether it is encoded."""
    patch_id: str
    x0: int
    y0: int
    x1: int
    y1: int
    strategy: str
    scale: float  # patch side / short image side
    round_index: int = 0
    level: int = -1  # hierarchy level for superpixel strategies (0 = finest)
    support: str | None = None  # key of an irregular membership mask (None = whole box)
    encode: bool = True  # False: membership-only region (evidence pooled, not re-encoded)

    def __post_init__(self) -> None:
        if not (self.x1 > self.x0 and self.y1 > self.y0):
            raise ValueError(f"degenerate patch {self}")
        if self.strategy not in STRATEGIES and self.strategy != "global":
            raise ValueError(f"unknown strategy {self.strategy!r}")

    @property
    def bbox(self) -> BBox:
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass
class PatchSet:
    """Selected patches plus the irregular supports they reference."""

    height: int
    width: int
    patches: list[Patch] = field(default_factory=list)
    label_maps: dict[str, np.ndarray] = field(default_factory=dict)  # name -> int H x W

    def encoded(self) -> list[Patch]:
        """Patches that are re-encoded by the VLM (membership-only regions excluded)."""
        return [p for p in self.patches if p.encode]



# --------------------------------------------------------------------------- utils
def image_seed(seed: int, sample_id: str) -> int:
    """Per-image seed derived from the global seed and the image id."""
    h = hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()
    return int(h[:8], 16)


def clip_box(cx: float, cy: float, w: float, h: float, width: int, height: int) -> BBox:
    """Box of size (w, h) centred at (cx, cy), shifted (not shrunk) into the image when it fits."""
    w = min(max(1, round(w)), width)
    h = min(max(1, round(h)), height)
    x0 = int(round(cx - w / 2.0))
    y0 = int(round(cy - h / 2.0))
    x0 = min(max(0, x0), width - w)
    y0 = min(max(0, y0), height - h)
    return (x0, y0, x0 + w, y0 + h)


def _pid(strategy: str, idx: int, round_index: int = 0) -> str:
    return f"{strategy[:4]}_r{round_index}_{idx:04d}"


# ---------------------------------------------------------------- 1. fixed grid
def fixed_grid(height: int, width: int, grid_sizes: Sequence[int], overlap: float = 0.0) -> list[Patch]:
    """For each n: an n x n tiling of the image; with ``overlap`` > 0 every tile is enlarged
    by that fraction (centre preserved, clipped). n = 1 yields the global view."""
    out: list[Patch] = []
    short = min(height, width)
    for n in grid_sizes:
        tw, th = width / n, height / n
        for iy in range(n):
            for ix in range(n):
                cx, cy = (ix + 0.5) * tw, (iy + 0.5) * th
                w, h = tw * (1 + overlap), th * (1 + overlap)
                x0 = max(0, int(math.floor(cx - w / 2)))
                y0 = max(0, int(math.floor(cy - h / 2)))
                x1 = min(width, int(math.ceil(cx + w / 2)))
                y1 = min(height, int(math.ceil(cy + h / 2)))
                strategy = "fixed_grid"
                out.append(Patch(_pid(strategy, len(out)), x0, y0, x1, y1, strategy,
                                 scale=min(x1 - x0, y1 - y0) / short, level=n))
    return out


# ------------------------------------------------------- 2. stochastic multiscale
def stochastic_multiscale(
    height: int, width: int, n: int, scale_range: tuple[float, float], seed: int,
    square: bool = True,
) -> list[Patch]:  # fmt: skip
    """``n`` patches with side ~ log-uniform(scale_range) x short side, uniform positions."""
    rng = np.random.default_rng(seed)
    short = min(height, width)
    out: list[Patch] = []
    lo, hi = math.log(scale_range[0]), math.log(scale_range[1])
    for _ in range(n):
        s = math.exp(rng.uniform(lo, hi))
        side = max(8, round(s * short))
        w = side if square else round(s * width)
        h = side if square else round(s * height)
        cx = rng.uniform(w / 2, max(w / 2, width - w / 2))
        cy = rng.uniform(h / 2, max(h / 2, height - h / 2))
        b = clip_box(cx, cy, w, h, width, height)
        out.append(Patch(_pid("stochastic_multiscale", len(out)), *b, "stochastic_multiscale",
                         scale=min(b[2] - b[0], b[3] - b[1]) / short))
    return out


# ------------------------------------------------------------- 3. superpixels
def slic_labels(image: np.ndarray, n_segments: int, compactness: float, work_side: int = 256) -> np.ndarray:
    """SLIC on a downsampled copy (long side ``work_side``); labels upsampled (nearest) to H x W.
    Labels are 0..K-1 and contiguous."""
    from skimage.segmentation import slic
    from skimage.transform import resize

    h, w = image.shape[:2]
    f = min(1.0, work_side / max(h, w))
    small = image if f >= 1.0 else (resize(image, (max(2, round(h * f)), max(2, round(w * f))),
                                           order=1, anti_aliasing=True, preserve_range=True))
    small = np.asarray(small, dtype=np.float64)
    if small.max() > 1.0:
        small = small / 255.0
    lab = slic(small, n_segments=n_segments, compactness=compactness, start_label=0,
               channel_axis=-1, enforce_connectivity=True)
    if f < 1.0:
        yi = np.minimum((np.arange(h) * lab.shape[0] / h).astype(int), lab.shape[0] - 1)
        xi = np.minimum((np.arange(w) * lab.shape[1] / w).astype(int), lab.shape[1] - 1)
        lab = lab[yi][:, xi]
    _, inv = np.unique(lab, return_inverse=True)
    return inv.reshape(h, w).astype(np.int32)


def _label_bboxes(labels: np.ndarray) -> dict[int, BBox]:
    from scipy import ndimage

    out: dict[int, BBox] = {}
    for i, sl in enumerate(ndimage.find_objects(labels + 1)):
        if sl is None:
            continue
        out[i] = (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
    return out


def regions_from_labels(
    labels: np.ndarray, name: str, strategy: str, level: int, encode: bool,
    context: float, min_side_frac: float, round_index: int = 0,
) -> list[Patch]:  # fmt: skip
    """One patch per label. The membership support is the label's pixels; the crop box is the
    label's bounding box enlarged by ``context`` (centre preserved), squared, with a minimum
    side of ``min_side_frac`` x short side."""
    h, w = labels.shape
    short = min(h, w)
    out: list[Patch] = []
    for lab, (x0, y0, x1, y1) in sorted(_label_bboxes(labels).items()):
        key = f"{name}:{lab}"
        side = max((x1 - x0), (y1 - y0)) * context
        side = max(side, min_side_frac * short)
        b = clip_box((x0 + x1) / 2, (y0 + y1) / 2, side, side, w, h)
        out.append(Patch(_pid(strategy, len(out), round_index), *b, strategy,
                         scale=min(b[2] - b[0], b[3] - b[1]) / short, level=level,
                         support=key, encode=encode, round_index=round_index))
    return out


# ------------------------------------------------- 4. hierarchical superpixels
def merge_hierarchy(image: np.ndarray, labels: np.ndarray, targets: Sequence[int]) -> list[np.ndarray]:
    """Greedy size-aware agglomeration on the region adjacency graph.

    Repeatedly merges the adjacent pair with the smallest Ward-like cost
    (n_a n_b / (n_a + n_b)) * ||mu_a - mu_b||^2 in RGB [0, 1]; returns the label map at each
    requested region count (descending).
    """
    img = image.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0
    k = int(labels.max()) + 1
    flat = labels.ravel()
    cnt = np.bincount(flat, minlength=k).astype(np.float64)
    mu = np.stack([np.bincount(flat, weights=img[..., c].ravel(), minlength=k) for c in range(3)], 1)
    mu = mu / np.maximum(cnt[:, None], 1)
    # adjacency from 4-neighbourhood
    a = np.concatenate([labels[:, :-1].ravel(), labels[:-1, :].ravel()])
    b = np.concatenate([labels[:, 1:].ravel(), labels[1:, :].ravel()])
    m = a != b
    pairs = np.unique(np.sort(np.stack([a[m], b[m]], 1), axis=1), axis=0)
    nbr: list[set[int]] = [set() for _ in range(k)]
    for i, j in pairs:
        nbr[i].add(int(j))
        nbr[j].add(int(i))
    parent = list(range(k))
    alive = [True] * k

    def cost(i: int, j: int) -> float:
        return float(cnt[i] * cnt[j] / (cnt[i] + cnt[j]) * np.sum((mu[i] - mu[j]) ** 2))

    heap = [(cost(int(i), int(j)), int(i), int(j)) for i, j in pairs]
    heapq.heapify(heap)
    n_alive = k
    outs: list[np.ndarray] = []
    want = sorted(set(t for t in targets if t < k), reverse=True)

    def snapshot() -> np.ndarray:
        root = np.arange(k)
        for i in range(k):
            r = i
            while parent[r] != r:
                r = parent[r]
            root[i] = r
        _, inv = np.unique(root, return_inverse=True)
        return inv[labels].astype(np.int32)

    for t in targets:
        if t >= k:
            outs.append(labels.copy())
    while heap and want:
        c, i, j = heapq.heappop(heap)
        if not (alive[i] and alive[j]) or j not in nbr[i]:
            continue
        if abs(c - cost(i, j)) > 1e-12:
            continue
        # merge j into i
        tot = cnt[i] + cnt[j]
        mu[i] = (mu[i] * cnt[i] + mu[j] * cnt[j]) / tot
        cnt[i] = tot
        alive[j] = False
        parent[j] = i
        for q in nbr[j]:
            if q == i:
                continue
            nbr[q].discard(j)
            nbr[q].add(i)
            nbr[i].add(q)
        nbr[i].discard(j)
        nbr[j] = set()
        for q in nbr[i]:
            heapq.heappush(heap, (cost(i, q), min(i, q), max(i, q)))
        n_alive -= 1
        while want and n_alive <= want[0]:
            outs.append(snapshot())
            want.pop(0)
    while want:  # graph exhausted (disconnected): return the current partition
        outs.append(snapshot())
        want.pop(0)
    return outs


# ------------------------------------------------------- initial selection driver
def select_initial_patches(image: np.ndarray, sample_id: str, cfg: dict, seed: int = 0) -> PatchSet:
    """Build the initial patch set from the configured strategies.

    ``cfg`` keys (all optional; a strategy is active when its block is present and
    ``enabled`` is not false): ``fixed_grid``, ``stochastic_multiscale``, ``superpixel``,
    ``hierarchical_superpixel``.
    """
    h, w = image.shape[:2]
    ps = PatchSet(height=h, width=w)

    def on(name: str) -> dict | None:
        c = cfg.get(name)
        if c is None or c.get("enabled", True) is False:
            return None
        return c

    if (c := on("fixed_grid")) is not None:
        ps.patches += fixed_grid(h, w, c.get("grid_sizes", [1, 2]), c.get("overlap", 0.0))
    if (c := on("stochastic_multiscale")) is not None:
        ps.patches += stochastic_multiscale(
            h, w, int(c.get("n", 8)), tuple(c.get("scale_range", (0.35, 0.75))),
            image_seed(seed, sample_id), c.get("square", True),
        )  # fmt: skip
    sp = on("superpixel")
    hs = on("hierarchical_superpixel")
    base = None
    if sp is not None or hs is not None:
        src = sp or hs
        base = slic_labels(image, int(src.get("n_segments", 200)), float(src.get("compactness", 10.0)),
                           int(src.get("work_side", 256)))
        ps.label_maps["superpixel"] = base
    if sp is not None:
        ps.patches += regions_from_labels(
            base, "superpixel", "superpixel", 0, bool(sp.get("encode", False)),
            float(sp.get("context", 1.5)), float(sp.get("min_side", 0.1)),
        )  # fmt: skip
    if hs is not None:
        levels = list(hs.get("levels", [24, 6]))
        encode_levels = set(hs.get("encode_levels", [len(levels)]))
        maps = merge_hierarchy(image, base, levels)
        for li, lab in enumerate(maps, start=1):
            ps.label_maps[f"hier{li}"] = lab
            ps.patches += regions_from_labels(
                lab, f"hier{li}", "hierarchical_superpixel", li, li in encode_levels,
                float(hs.get("context", 1.3)), float(hs.get("min_side", 0.25)),
            )  # fmt: skip
    return dedupe_encoded(ps, float(cfg.get("dedupe_iou", 0.85)))


def box_iou(a: BBox, b: BBox) -> float:
    """Intersection over union of two boxes."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def dedupe_encoded(ps: PatchSet, iou_thr: float) -> PatchSet:
    """An encoded patch whose crop box nearly duplicates an earlier encoded crop is kept as a
    membership-only region (its evidence is pooled from the existing crops)."""
    kept: list[BBox] = []
    out: list[Patch] = []
    for p in ps.patches:
        if p.encode and any(box_iou(p.bbox, k) >= iou_thr for k in kept):
            p = Patch(**{**p.__dict__, "encode": False})
        if p.encode:
            kept.append(p.bbox)
        out.append(p)
    ps.patches = out
    return ps


# ------------------------------------------------------------- superset and budgets
TYPES = ("fixed_grid", "stochastic_multiscale", "hierarchical_superpixel", "superpixel")


@dataclass(frozen=True)
class Budget:
    """A patch budget: grids up to grid x grid, the first `random` random squares, hierarchical levels, superpixel boxes."""
    grid: int = 2  # largest n of the n x n grids (1 .. grid)
    random: int = 4  # first k random multi-scale crops
    hier: str = "L2"  # "none" | "L2" | "L1L2"
    superpixel: int = 0  # evenly spaced superpixel crops

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def name(self) -> str:
        return f"g{self.grid}_r{self.random}_{self.hier}_sp{self.superpixel}"


def superset_cfg(base_ps_cfg: dict, spec: dict) -> dict:
    """Generator settings of the superset (every patch any budget can use; no de-duplication)."""
    c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base_ps_cfg.items()}
    c["fixed_grid"] = {**c["fixed_grid"], "grid_sizes": list(range(1, int(spec["max_grid"]) + 1))}
    c["stochastic_multiscale"] = {**c["stochastic_multiscale"], "n": int(spec["max_random"])}
    c["hierarchical_superpixel"] = {**c["hierarchical_superpixel"], "encode_levels": [1, 2]}
    c["superpixel"] = {**c["superpixel"], "encode": True}
    c["dedupe_iou"] = 1.01  # dedupe per budget, not here
    return c


def superset_patches(img: np.ndarray, sample_id: str, base_ps_cfg: dict, spec: dict, seed: int) -> PatchSet:
    """The patch superset of one image (see the module docstring)."""
    ps = select_initial_patches(img, sample_id, superset_cfg(base_ps_cfg, spec), seed)
    sp_idx = [i for i, p in enumerate(ps.patches) if p.strategy == "superpixel"]
    keep = set(np.round(np.linspace(0, len(sp_idx) - 1, int(spec["max_superpixel"]))).astype(int).tolist()) \
        if sp_idx and spec["max_superpixel"] else set()  # fmt: skip
    out = []
    for k, i in enumerate(sp_idx):
        out.append((i, k in keep))
    off = {i for i, on in out if not on}
    ps.patches = [Patch(**{**p.__dict__, "encode": False}) if i in off else p for i, p in enumerate(ps.patches)]
    return ps


def patch_meta(ps: PatchSet, h: int, w: int) -> list[dict]:
    """Per encoded patch: type, index within its type, level, area-based side fraction."""
    counters: dict[str, int] = {}
    out = []
    for p in ps.encoded():
        k = counters.get(p.strategy, 0)
        counters[p.strategy] = k + 1
        x0, y0, x1, y1 = p.bbox
        out.append({"strategy": p.strategy, "idx": k, "level": p.level, "bbox": p.bbox,
                    "frac": float(np.sqrt((x1 - x0) * (y1 - y0) / float(w * h))),
                    "is_global": p.bbox == (0, 0, w, h)})  # fmt: skip
    return out


def iou_matrix(meta: list[dict]) -> np.ndarray:
    """Pairwise IoU of the patches described by ``meta``."""
    b = np.array([m["bbox"] for m in meta], dtype=np.float64).reshape(-1, 4)
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return np.where(inter > 0, inter / (area[:, None] + area[None, :] - inter), 0.0)


def budget_mask(meta: list[dict], b: Budget, dedupe_iou: float = 0.8, iou: np.ndarray | None = None) -> np.ndarray:
    """Patches of one budget, dropping any patch with IoU >= dedupe_iou to an earlier kept patch."""
    if iou is None:
        iou = iou_matrix(meta)
    sel = np.zeros(len(meta), bool)
    for j, m in enumerate(meta):
        s = m["strategy"]
        if s == "fixed_grid":
            ok = m["level"] <= b.grid
        elif s == "stochastic_multiscale":
            ok = m["idx"] < b.random
        elif s == "hierarchical_superpixel":
            ok = b.hier == "L1L2" or (b.hier == "L2" and m["level"] == 2)
        else:
            ok = m["idx"] < b.superpixel
        if ok and not bool((iou[j, sel] >= dedupe_iou).any()):
            sel[j] = True
    return sel


def size_factor(meta: list[dict], target_frac: float | None, sigma: float) -> np.ndarray:
    """Size-word weighting: crops whose side fraction is near ``target_frac`` get more weight
    (log-Gaussian); 1 everywhere when the text states no size."""
    f = np.array([m["frac"] for m in meta])
    if target_frac is None:
        return np.ones_like(f)
    return np.exp(-((np.log(f) - np.log(target_frac)) ** 2) / (2 * sigma**2))


SCALE_EDGES = (0.2, 0.35, 0.5, 0.75)


def table_index(meta: list[dict]) -> np.ndarray:
    """(type, scale bin) cell of each crop for the learned weight table: 4 types x 5 bins."""
    t = np.array([TYPES.index(m["strategy"]) for m in meta])
    b = np.searchsorted(np.array(SCALE_EDGES), np.array([m["frac"] for m in meta]), side="right")
    return t * (len(SCALE_EDGES) + 1) + b


def grid_labels(lm: np.ndarray, h: int, w: int, g: int) -> np.ndarray:
    """Superpixel label map sampled at the centres of a g x g fusion grid, relabelled 0..K-1."""
    yi = np.minimum(((np.arange(g) + 0.5) * h / g).astype(int), h - 1)
    xi = np.minimum(((np.arange(g) + 0.5) * w / g).astype(int), w - 1)
    _, inv = np.unique(lm[yi][:, xi], return_inverse=True)
    return inv.reshape(g, g).astype(np.int32)
