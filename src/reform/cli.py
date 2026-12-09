"""Command-line interface: ``reform <command> --help`` lists the options of every step.

Steps of the method, in order (``docs/reproducibility.md`` gives the full sequence):

    reform size-priors      size-word area priors from the source training masks
    reform train            train one plug-in (one VLM, one source)
    reform cache            patch supersets of all images (shared by every model)
    reform learn-policy     patch policy of one plug-in on source validation data
    reform predict          fused maps of one plug-in on its validation and test sets
    reform ensemble         average the members' maps
    reform evaluate         decision layer on validation data, Dice on the test sets

Model files are loaded offline (``HF_HUB_OFFLINE=1``) from the pinned cache written by
``scripts/download_vlms.py``; set ``REFORM_ONLINE=1`` to allow network access.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _device(arg: str) -> str:
    import torch

    if arg != "auto":
        return arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def _common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", default="configs/reform.yaml", help="method configuration")
    ap.add_argument("--override", nargs="*", default=[], help="override files applied in order (e.g. configs/ablations/*.yaml)")
    ap.add_argument("--members", default="configs/members.yaml", help="ensemble members (VLM, fusion depth)")


def _member(a, members: dict) -> tuple[str, str, int, dict]:
    """(output name, VLM, fusion depth, policy constraints) of the requested member."""
    m = members[a.member]
    return (a.name or a.member), m["vlm"], int(m["n_fuse"]), m.get("policy_constraints", {}) or {}


def _segmentator(c: dict, pins: dict, vlm: str, n_fuse: int, ckpt_dir: Path, heads, device: str):
    from reform.config import model_config, segmentator_config
    from reform.encoders import build_encoder
    from reform.fusion import Segmentator
    from reform.plugin import load_plugin

    enc = build_encoder(vlm, pins, c["encoder"]["taps"], c["encoder"]["size"], device)
    loaded = {h: load_plugin(enc, model_config(c, n_fuse), ckpt_dir / f"{h}.pt", device)[0] for h in heads}
    return Segmentator(loaded, segmentator_config(c), device)


def main(argv=None) -> int:
    """Entry point of the ``reform`` command."""
    if os.environ.get("REFORM_ONLINE") != "1":
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    ap = argparse.ArgumentParser(prog="reform", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("size-priors", help="size-word area priors from source training masks")
    p.add_argument("--out", default="reference/size_priors.json")

    p = sub.add_parser("train", help="train one plug-in")
    _common(p)
    p.add_argument("--member", required=True)
    p.add_argument("--name", default="", help="output folder name (default: the member name)")
    p.add_argument("--source", required=True)
    p.add_argument("--out", default="runs/checkpoints")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke test)")

    p = sub.add_parser("cache", help="patch supersets of every image")
    _common(p)
    p.add_argument("--out", default="runs/patch_cache")
    p.add_argument("--datasets", nargs="+", default=None, help="default: all 14 datasets")
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--check", action="store_true", help="print the content sha256 of every cache file")

    for cmd, hlp in (("learn-policy", "patch policy of one plug-in"), ("predict", "fused maps of one plug-in")):
        p = sub.add_parser(cmd, help=hlp)
        _common(p)
        p.add_argument("--member", required=True)
        p.add_argument("--name", default="")
        p.add_argument("--source", required=True)
        p.add_argument("--checkpoints", default="runs/checkpoints")
        p.add_argument("--cache", default="runs/patch_cache")
        p.add_argument("--priors", default="reference/size_priors.json")
        p.add_argument("--device", default="auto")
        p.add_argument("--limit", type=int, default=0, help="first N images only (smoke test)")
    lp = sub.choices["learn-policy"]
    lp.add_argument("--out", default="runs/policies")
    lp.add_argument("--heads", nargs="+", default=["best"], help="checkpoints to learn a policy for")
    pp = sub.choices["predict"]
    pp.add_argument("--policies", default="reference/policies", help="folder with <member>/<source>.json")
    pp.add_argument("--out", default="runs/predictions")
    pp.add_argument("--head", default="best")
    pp.add_argument("--variants", nargs="+", default=["learned"], choices=["learned", "uniform_rel"])
    pp.add_argument("--splits", nargs="+", default=["val", "test"])
    pp.add_argument("--datasets", nargs="*", default=None)
    pp.add_argument("--sigma-g", type=float, default=None, help="edge scale of the fusion graph (default: config)")
    pp.add_argument("--lambda-sp", type=float, default=None, help="superpixel-term strength (default: config)")
    pp.add_argument("--sp-segments", type=int, default=None, help="SLIC segments of the superpixel term (default: cached map)")

    p = sub.add_parser("ensemble", help="average the members' maps")
    p.add_argument("--predictions", default="runs/predictions")
    p.add_argument("--members", nargs="+", default=["biomedclip", "open_pmc_clip", "unimed_clip", "pubmedclip"])
    p.add_argument("--out", default="runs/predictions/ensemble")
    p.add_argument("--weights", default=None,
                   help="YAML/JSON file with {source: {member: weight}} or a 'weights' section (default: equal weights)")

    p = sub.add_parser("evaluate", help="decision layer + Dice on the test sets")
    p.add_argument("--config", default="configs/reform.yaml")
    p.add_argument("--model", required=True, help="prediction folder of one model, e.g. runs/predictions/ensemble")
    p.add_argument("--folder", default="learned", help="fusion variant subfolder (learned | uniform_rel)")
    p.add_argument("--priors", default="reference/size_priors.json")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)

    a = ap.parse_args(argv)
    from reform.config import load_config, load_members

    if a.cmd == "size-priors":
        from reform.data import SOURCES, load_mask, read_split
        from reform.text import size_priors

        res = size_priors(SOURCES, read_split, load_mask)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        return 0

    if a.cmd == "evaluate":
        from reform.evaluate import evaluate

        c = load_config(a.config)
        priors = json.loads(Path(a.priors).read_text())["priors"]
        evaluate(Path(a.model), Path(a.out), c["decision"], priors, folder=a.folder, workers=a.workers, name=Path(a.model).name)
        return 0

    if a.cmd == "ensemble":
        import yaml

        from reform.ensemble import build_ensemble

        w = yaml.safe_load(Path(a.weights).read_text()) if a.weights else None
        w = w.get("weights", w) if isinstance(w, dict) else w
        build_ensemble(Path(a.predictions), a.members, Path(a.out), w)
        return 0

    c = load_config(a.config, a.override)
    if a.cmd == "cache":
        from reform.cache import build_cache, cache_digest
        from reform.data import COLUMNS

        out = Path(a.out)
        if a.check:
            print(json.dumps({f.name: cache_digest(f) for f in sorted(out.glob("*.pkl"))}, indent=1))
            return 0
        build_cache(c, out, a.datasets or COLUMNS, a.splits, a.workers)
        return 0

    from reform.encoders import load_pins

    pins = load_pins(c["vlms"])
    members = load_members(a.members)
    name, vlm, n_fuse, constraints = _member(a, members)
    device = _device(a.device)

    if a.cmd == "train":
        from reform.train import train_plugin

        train_plugin(c, pins, vlm, a.source, Path(a.out) / name / a.source, n_fuse=n_fuse, device=device,
                     max_steps=a.max_steps)  # fmt: skip
        return 0

    from reform.cache import load_cache

    ckpt = Path(a.checkpoints) / name / a.source
    priors = json.loads(Path(a.priors).read_text())["priors"].get(a.source, {})

    if a.cmd == "learn-policy":
        from reform.policy import learn_policy

        seg = _segmentator(c, pins, vlm, n_fuse, ckpt, a.heads, device)
        cache = load_cache(Path(a.cache), a.source, "val") if a.cache else None
        cons = constraints.get(a.source, {})
        rec = learn_policy(seg, a.source, c, priors, cache, min_patches=float(cons.get("min_patches", 0.0)),
                           max_patches=float(cons.get("max_patches", float("inf"))),
                           exclude_default=bool(cons.get("exclude_default", False)), limit=a.limit)  # fmt: skip
        rec = {"member": name, "vlm": vlm, **rec}
        dst = Path(a.out) / name / f"{a.source}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(rec, indent=1))
        return 0

    if a.cmd == "predict":
        from dataclasses import replace

        from reform.predict import predict

        seg = _segmentator(c, pins, vlm, n_fuse, ckpt, [a.head], device)
        if a.sigma_g is not None:
            seg.cfg = replace(seg.cfg, sigma_g=float(a.sigma_g))
        if a.lambda_sp is not None:
            seg.cfg = replace(seg.cfg, lambda_sp=float(a.lambda_sp))
        pol = json.loads((Path(a.policies) / name / f"{a.source}.json").read_text())["heads"][a.head]["chosen"]
        predict(seg, a.source, c, pol, priors, Path(a.cache), Path(a.out) / name / a.source, head=a.head,
                variants=tuple(a.variants), splits=tuple(a.splits), datasets=a.datasets, limit=a.limit,
                sp_segments=a.sp_segments)  # fmt: skip
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
