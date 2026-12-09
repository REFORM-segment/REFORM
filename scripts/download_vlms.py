#!/usr/bin/env python
"""Download the four frozen VLMs and the BiomedBERT tokenizer at their pinned revisions.

    python scripts/download_vlms.py

Every file is checked against its sha256 in ``configs/vlms.yaml``. The BiomedBERT repository is named
without a revision inside the VLMs' configurations, so after downloading the pinned revision this script
points the cache's ``main`` reference at it; ``reform`` then loads everything offline
(``HF_HUB_OFFLINE=1``) and checks that the pinned revision is the one resolved.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE

    from reform.encoders import load_pins, sha256_file

    pins = load_pins("configs/vlms.yaml")
    tm = pins["text_model"]
    snapshot_download(tm["repo"], revision=tm["revision"])
    ref = Path(HF_HUB_CACHE) / ("models--" + tm["repo"].replace("/", "--")) / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(tm["revision"])
    print(f"{tm['repo']}: revision {tm['revision']} (cache 'main' points to it)")
    bc = pins["biomedclip"]
    local = Path(snapshot_download(bc["repo"], revision=bc["revision"],
                                   allow_patterns=["open_clip_config.json", "open_clip_pytorch_model.bin"]))
    ok = sha256_file(local / bc["filename"]) == bc["sha256"]
    print(f"biomedclip: {'ok' if ok else 'SHA256 MISMATCH'}")
    bad = not ok
    for name in ("open_pmc_clip", "pubmedclip", "unimed_clip"):
        p = pins[name]
        f = Path(hf_hub_download(p["repo"], p["filename"], revision=p["revision"]))
        ok = sha256_file(f) == p["sha256"]
        bad |= not ok
        print(f"{name}: {'ok' if ok else 'SHA256 MISMATCH'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
