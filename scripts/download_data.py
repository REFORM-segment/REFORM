#!/usr/bin/env python
"""Download the benchmark data at the pinned revision, verify every zip and unpack it.

    python scripts/download_data.py [--root data/medclipseg] [--datasets BUSI Kvasir ...]

The zips are checked against the sha256 values in ``configs/data.yaml`` before unpacking; afterwards
the number of test images per dataset is checked. Licence of the data: CC-BY-NC-4.0 (see the
dataset card); the data are not redistributed by this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import zipfile
from pathlib import Path

import yaml


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("REFORM_DATA_ROOT", "data/medclipseg"))
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--keep-zips", action="store_true")
    a = ap.parse_args(argv)
    from huggingface_hub import hf_hub_download

    c = yaml.safe_load(Path(a.config).read_text())
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets or list(c["zips"]):
        z = Path(hf_hub_download(c["repo"], f"{ds}.zip", repo_type=c["repo_type"], revision=c["revision"]))
        got = sha256(z)
        if got != c["zips"][ds]:
            print(f"{ds}.zip: sha256 {got} differs from the pinned {c['zips'][ds]}", file=sys.stderr)
            return 1
        with zipfile.ZipFile(z) as f:
            f.extractall(root)
        n = len(list((root / ds / "Test_Folder" / "img").iterdir()))
        status = "ok" if n == c["test_images"][ds] else f"EXPECTED {c['test_images'][ds]}"
        print(f"{ds}: verified, {n} test images ({status})", flush=True)
        if status != "ok":
            return 1
        if not a.keep_zips:
            z.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
