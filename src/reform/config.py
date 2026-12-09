"""Configuration loading: ``configs/reform.yaml`` plus optional override files (deep-merged in order)."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from reform.fusion import SegmentatorConfig

DEFAULT_CONFIG = Path("configs/reform.yaml")
DEFAULT_MEMBERS = Path("configs/members.yaml")


def deep_merge(base: dict, over: dict) -> dict:
    """``base`` updated recursively by ``over`` (a ``None`` value replaces, it does not delete)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path = DEFAULT_CONFIG, overrides: list[str | Path] | None = None) -> dict:
    """The method configuration with override files applied in order."""
    c = yaml.safe_load(Path(path).read_text())
    for o in overrides or []:
        c = deep_merge(c, yaml.safe_load(Path(o).read_text()))
    return c


def load_members(path: str | Path = DEFAULT_MEMBERS) -> dict:
    """``{member name: {vlm, n_fuse, policy_constraints}}`` of the ensemble."""
    return yaml.safe_load(Path(path).read_text())["members"]


def model_config(c: dict, n_fuse: int | None = None) -> dict:
    """The ``model`` section with the member's fusion depth."""
    m = dict(c["model"])
    if n_fuse:
        m["n_fuse"] = int(n_fuse)
    return m


def segmentator_config(c: dict) -> SegmentatorConfig:
    """SegmentatorConfig from the ``segmentator`` section."""
    s = dict(c["segmentator"])
    s["sp_levels"] = tuple(s.get("sp_levels", ("superpixel",)))
    return SegmentatorConfig(**s)
