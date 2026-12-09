#!/usr/bin/env python
"""Download the released REFORM files (trained plug-ins and fused maps) and verify their checksums.

    python scripts/download_artifacts.py [--what checkpoints predictions] [--out artifacts]
    python scripts/download_artifacts.py --from-zip path/to/reform_checkpoints_v1.0.0.zip   # e.g. from Zenodo

Files come from the Hugging Face Hub (``configs/artifacts.yaml``) or from archives downloaded by hand
from the Zenodo record. Each extracted file is checked against ``reference/artifacts_sha256.txt``.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import yaml


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def folder_digest(d: Path) -> str:
    """sha256 over the sorted lines '<relative path> <file sha256>' of every file in a folder."""
    lines = sorted(f"{f.relative_to(d).as_posix()} {sha256(f)}" for f in d.rglob("*") if f.is_file())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def verify(out: Path, sums: Path, prefix: str) -> int:
    """Check every listed file (or folder, path ending in '/') under ``prefix``."""
    bad = n = 0
    for line in sums.read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        if not rel.startswith(prefix + "/"):
            continue
        n += 1
        f = out / rel
        got = (folder_digest(f) if rel.endswith("/") else sha256(f)) if f.exists() else None
        if got != digest:
            bad += 1
            if bad <= 5:
                print(f"checksum mismatch or missing: {rel}", file=sys.stderr)
    print(f"{prefix}: {n - bad}/{n} files verified")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", nargs="+", default=["checkpoints", "predictions"], choices=["checkpoints", "predictions"])
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--from-zip", nargs="*", default=None, help="local archives instead of downloading")
    ap.add_argument("--config", default="configs/artifacts.yaml")
    ap.add_argument("--sums", default="reference/artifacts_sha256.txt")
    a = ap.parse_args(argv)
    c = yaml.safe_load(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    zips = [Path(z) for z in a.from_zip] if a.from_zip else []
    if not zips:
        from huggingface_hub import hf_hub_download

        for w in a.what:
            zips.append(Path(hf_hub_download(c["huggingface"]["repo"], c["archives"][w], revision=c["huggingface"]["revision"])))
    for z in zips:
        with zipfile.ZipFile(z) as f:
            f.extractall(out)
        print(f"extracted {z.name}")
    bad = sum(verify(out, Path(a.sums), w) for w in a.what)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
