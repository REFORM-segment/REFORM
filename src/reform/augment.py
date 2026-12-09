"""Training-time augmentation of the plug-in.

Generic part (all sources): every training sample is a *patch*, a random box (or the whole image),
optionally rotated and flipped, resized to S x S, followed by photometric jitter. ``coords`` holds,
for every output pixel, the normalised (x, y) position of its source location in the original image,
so the image-level location words of the sentence stay meaningful for any patch. The same affine
helpers (``patch_affine``, ``warp``, ``coords_from_affine``) cut the patches at inference time.

Modality-specific part (``apply_modality_aug``): transforms that mimic how scanners and acquisition
settings differ between hospitals. They change only the appearance of a training patch, never the
mask, and run after the generic augmentation. All probabilities and strengths come from
``train.dg_aug`` in ``configs/reform.yaml``; they were fixed a priori, not tuned on data.

| modality   | transforms                                                                    |
|------------|-------------------------------------------------------------------------------|
| ultrasound | speckle (spatially correlated, multiplicative), depth gain, low-frequency gain field, resolution loss, JPEG |
| endoscopy  | colour cast, vignetting, specular highlights, motion blur, JPEG, resolution loss |
| dermoscopy | colour-constancy shift, illumination gradient, vignetting, resolution loss, JPEG |
| mri        | bias field (smooth multiplicative), Rician noise, resolution loss               |
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AugConfig:
    """Settings of the generic training augmentation (patch sampling, geometry, photometry)."""
    size: int = 320
    p_full: float = 0.3
    min_area: float = 0.2
    max_area: float = 1.0
    aspect: tuple[float, float] = (0.75, 1.3333)
    p_rot: float = 0.5
    max_rot: float = 20.0
    p_hflip: float = 0.5
    p_vflip: float = 0.2
    brightness: float = 0.25
    contrast: float = 0.25
    saturation: float = 0.3
    hue: float = 0.04
    gamma: tuple[float, float] = (0.7, 1.5)
    p_gamma: float = 0.3
    p_blur: float = 0.2
    p_noise: float = 0.2
    noise_std: float = 0.04
    p_gray: float = 0.1


def patch_affine(box: tuple[float, float, float, float], size: int, angle_deg: float = 0.0,
                 hflip: bool = False, vflip: bool = False) -> np.ndarray:
    """2x3 matrix mapping output pixel centers (u, v) to source image coordinates (x, y)."""
    x0, y0, x1, y1 = box
    sx, sy = (x1 - x0) / size, (y1 - y0) / size
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    fx = -1.0 if hflip else 1.0
    fy = -1.0 if vflip else 1.0
    # (u, v) -> centered, flipped, scaled, rotated, translated
    M = np.array([[ca * sx * fx, -sa * sy * fy, 0.0], [sa * sx * fx, ca * sy * fy, 0.0]])
    c = size / 2.0
    M[:, 2] = np.array([cx, cy]) - M[:, :2] @ np.array([c, c])
    return M


def coords_from_affine(M: np.ndarray, size: int, width: int, height: int) -> np.ndarray:
    """Original-image (x, y) of every output pixel, normalised to [0, 1]: array [2, size, size]."""
    u, v = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    x = M[0, 0] * u + M[0, 1] * v + M[0, 2]
    y = M[1, 0] * u + M[1, 1] * v + M[1, 2]
    return np.stack([x / width, y / height]).astype(np.float32)


def index_map(M: np.ndarray) -> np.ndarray:
    """Convert a continuous-coordinate map (pixel j spans [j, j+1)) to OpenCV's
    pixel-index convention (pixel j centred at j)."""
    Mi = M.astype(np.float64).copy()
    Mi[:, 2] = M[:, :2] @ np.array([0.5, 0.5]) + M[:, 2] - 0.5
    return Mi


def warp(img: np.ndarray, M: np.ndarray, size: int, nearest: bool = False) -> np.ndarray:
    """Sample ``img`` on the S x S output grid; ``M`` maps output -> source (continuous)."""
    flag = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(img, index_map(M), (size, size), flags=flag | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def sample_box(rng: np.random.Generator, w: int, h: int, cfg: AugConfig) -> tuple[float, float, float, float]:
    """Random patch box: the whole image with probability p_full, else a box of random area and aspect ratio."""
    if rng.random() < cfg.p_full:
        return (0.0, 0.0, float(w), float(h))
    for _ in range(10):
        area = rng.uniform(cfg.min_area, cfg.max_area) * w * h
        ar = math.exp(rng.uniform(math.log(cfg.aspect[0]), math.log(cfg.aspect[1])))
        bw, bh = math.sqrt(area * ar), math.sqrt(area / ar)
        if bw <= w and bh <= h:
            x0 = rng.uniform(0, w - bw)
            y0 = rng.uniform(0, h - bh)
            return (x0, y0, x0 + bw, y0 + bh)
    return (0.0, 0.0, float(w), float(h))


def photometric(img: np.ndarray, rng: np.random.Generator, cfg: AugConfig) -> np.ndarray:
    """Brightness/contrast, hue/saturation, gamma, blur, noise and greyscale jitter; returns float32 in [0, 1]."""
    x = img.astype(np.float32) / 255.0
    if rng.random() < 0.8:
        b = 1.0 + rng.uniform(-cfg.brightness, cfg.brightness)
        c = 1.0 + rng.uniform(-cfg.contrast, cfg.contrast)
        mean = x.mean()
        x = (x - mean) * c + mean * b
    if rng.random() < 0.5:
        hsv = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-cfg.hue, cfg.hue) * 360.0) % 360.0
        hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + rng.uniform(-cfg.saturation, cfg.saturation)), 0, 1)
        x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if rng.random() < cfg.p_gamma:
        x = np.clip(x, 0, 1) ** rng.uniform(*cfg.gamma)
    if rng.random() < cfg.p_blur:
        s = rng.uniform(0.5, 1.5)
        x = cv2.GaussianBlur(x, (0, 0), s)
    if rng.random() < cfg.p_noise:
        x = x + rng.normal(0, rng.uniform(0, cfg.noise_std), x.shape).astype(np.float32)
    if rng.random() < cfg.p_gray:
        g = x.mean(axis=2, keepdims=True)
        x = np.repeat(g, 3, axis=2)
    return np.clip(x, 0, 1)


def augment_patch(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator, cfg: AugConfig):
    """One training sample: (patch image in [0, 1], mask, coordinate map, valid-pixel map), all S x S."""
    h, w = mask.shape
    box = sample_box(rng, w, h, cfg)
    ang = rng.uniform(-cfg.max_rot, cfg.max_rot) if rng.random() < cfg.p_rot else 0.0
    M = patch_affine(box, cfg.size, ang, rng.random() < cfg.p_hflip, rng.random() < cfg.p_vflip)
    im = warp(img, M, cfg.size)
    valid = warp(np.ones((h, w), np.uint8), M, cfg.size, nearest=True)
    m = warp(mask.astype(np.uint8), M, cfg.size, nearest=True)
    co = coords_from_affine(M, cfg.size, w, h)
    im = photometric(im, rng, cfg) * valid[..., None]
    return im, m.astype(np.float32), co, valid.astype(np.float32)


# ----------------------------------------------------------------- modality-specific

Rng = np.random.Generator


def _u(rng: Rng, lohi) -> float:
    lo, hi = lohi
    return float(rng.uniform(lo, hi))


def _grid(h: int, w: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (xx + 0.5) / w * 2 - 1, (yy + 0.5) / h * 2 - 1  # [-1, 1]


def degrade_resolution(x, rng, factor):
    """Down- and up-sampling by a random factor (resolution loss)."""
    h, w = x.shape[:2]
    f = _u(rng, factor)
    small = cv2.resize(x, (max(8, round(w * f)), max(8, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(x, rng, quality):
    """JPEG compression at a random quality."""
    q = int(round(_u(rng, quality)))
    ok, buf = cv2.imencode(".jpg", np.round(np.clip(x, 0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0 if ok else x


def smooth_field(rng, h, w, cells, strength):
    """Multiplicative low-frequency field with values in about [1 - s, 1 + s]."""
    n = int(rng.integers(cells[0], cells[1] + 1))
    s = _u(rng, strength)
    g = rng.uniform(1 - s, 1 + s, (n, n)).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)


def speckle(x, rng, strength, grain):
    """Spatially correlated multiplicative noise (ultrasound speckle)."""
    h, w = x.shape[:2]
    gs = max(1.0, _u(rng, grain))
    n = rng.normal(0.0, 1.0, (max(2, int(h / gs)), max(2, int(w / gs)))).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)
    return x * (1.0 + _u(rng, strength) * n)[..., None]


def depth_gain(x, rng, strength):
    """Linear gain ramp along the vertical axis (ultrasound depth attenuation)."""
    h = x.shape[0]
    a = float(rng.uniform(-1, 1)) * _u(rng, strength)
    ramp = 1.0 + a * np.linspace(-1, 1, h, dtype=np.float32)
    return x * ramp[:, None, None]


def vignette(x, rng, strength):
    """Radial light fall-off around a random centre."""
    h, w = x.shape[:2]
    xx, yy = _grid(h, w)
    cx, cy = rng.uniform(-0.2, 0.2, 2)
    r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / 2.0
    return x * np.clip(1.0 - _u(rng, strength) * r2, 0.0, 1.0)[..., None]


def colour_cast(x, rng, amount):
    """Random per-channel gain."""
    a = _u(rng, (0.0, amount)) if np.isscalar(amount) else _u(rng, amount)
    gains = 1.0 + rng.uniform(-a, a, 3).astype(np.float32)
    return x * gains[None, None, :]


def illumination_gradient(x, rng, strength):
    """Linear illumination gradient in a random direction."""
    h, w = x.shape[:2]
    xx, yy = _grid(h, w)
    th = rng.uniform(0, 2 * np.pi)
    s = _u(rng, strength)
    return x * (1.0 + s * (np.cos(th) * xx + np.sin(th) * yy) / 2.0)[..., None]


def specular(x, rng, n_max, radius):
    """Bright Gaussian highlights (endoscopic specular glare)."""
    h, w = x.shape[:2]
    out = x.copy()
    for _ in range(int(rng.integers(1, n_max + 1))):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r = max(1.0, _u(rng, radius) * min(h, w))
        yy, xx = np.ogrid[0:h, 0:w]
        blob = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))).astype(np.float32) * rng.uniform(0.6, 1.0)
        out = np.maximum(out, blob[..., None])
    return out


def motion_blur(x, rng, kmax):
    """Linear motion blur with a random kernel length and direction."""
    k = int(rng.integers(3, max(3, kmax) + 1)) | 1
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
    ker = cv2.warpAffine(ker, M, (k, k))
    ker /= max(ker.sum(), 1e-6)
    return cv2.filter2D(x, -1, ker)


def rician_noise(x, rng, sigma):
    """Rician noise (MRI magnitude noise)."""
    s = _u(rng, sigma)
    n1 = rng.normal(0, s, x.shape[:2]).astype(np.float32)[..., None]
    n2 = rng.normal(0, s, x.shape[:2]).astype(np.float32)[..., None]
    return np.sqrt((x + n1) ** 2 + n2**2)


def bias_field(x, rng, cells, strength):
    """Smooth multiplicative field (MRI bias field)."""
    h, w = x.shape[:2]
    return x * smooth_field(rng, h, w, cells, strength)[..., None]


def gain_field(x, rng, cells, strength):
    """Smooth multiplicative field (ultrasound gain inhomogeneity)."""
    return bias_field(x, rng, cells, strength)


TRANSFORMS: dict[str, Callable] = {
    "resolution": lambda x, r, c: degrade_resolution(x, r, c["factor"]),
    "jpeg": lambda x, r, c: jpeg(x, r, c["quality"]),
    "speckle": lambda x, r, c: speckle(x, r, c["strength"], c["grain"]),
    "depth_gain": lambda x, r, c: depth_gain(x, r, c["strength"]),
    "gain_field": lambda x, r, c: gain_field(x, r, c["cells"], c["strength"]),
    "vignette": lambda x, r, c: vignette(x, r, c["strength"]),
    "colour_cast": lambda x, r, c: colour_cast(x, r, c["amount"]),
    "illumination": lambda x, r, c: illumination_gradient(x, r, c["strength"]),
    "specular": lambda x, r, c: specular(x, r, c["n_max"], c["radius"]),
    "motion_blur": lambda x, r, c: motion_blur(x, r, c["kmax"]),
    "rician": lambda x, r, c: rician_noise(x, r, c["sigma"]),
    "bias_field": lambda x, r, c: bias_field(x, r, c["cells"], c["strength"]),
}


def apply_modality_aug(im: np.ndarray, valid: np.ndarray, rng: Rng, spec: dict) -> np.ndarray:
    """``im`` float32 [0, 1] HxWx3 patch (outside-image pixels already 0), ``valid`` HxW in {0, 1},
    ``spec`` = {transform_name: {p: prob, ...params}} in application order."""
    x = im.astype(np.float32, copy=True)
    for name, c in spec.items():
        if rng.random() < float(c["p"]):
            x = TRANSFORMS[name](x, rng, c).astype(np.float32)
    return np.clip(x, 0.0, 1.0) * valid[..., None].astype(np.float32)
