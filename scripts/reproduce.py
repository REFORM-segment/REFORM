#!/usr/bin/env python
"""Reproduce the paper's results at one of three levels.

    python scripts/reproduce.py eval   [--artifacts artifacts]   # CPU, ~15 min: from the released maps
    python scripts/reproduce.py infer  [--artifacts artifacts]   # GPU: from the released plug-ins
    python scripts/reproduce.py full                             # GPU, ~40 GPU-hours: train everything

Every level ends with ``scripts/paper_tables.py --check``, which compares all numbers of the paper with
``reference/expected_numbers.json``. Level ``eval`` must match exactly. Levels ``infer`` and ``full`` re-run
GPU computations in half precision and are expected to agree within the tolerances of
``docs/reproducibility.md`` rather than to the last digit. ``--dry-run`` prints the commands only.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

MEMBERS = ["biomedclip", "open_pmc_clip", "unimed_clip", "pubmedclip"]
SOURCES = ["BUSI", "Kvasir", "ISIC", "BTMRI"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("level", choices=["eval", "infer", "full"])
    ap.add_argument("--artifacts", default="artifacts", help="released files (scripts/download_artifacts.py)")
    ap.add_argument("--runs", default="runs", help="working folder for checkpoints, caches, maps and evaluations")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    art, runs = Path(a.artifacts), Path(a.runs)
    py = [sys.executable]
    cmds: list[list[str]] = []
    if a.level == "eval":
        pred = art / "predictions"
        # rebuild the ensemble from the released member maps (it must equal the released ensemble maps)
        ens = runs / "ensemble_rebuilt"
        cmds.append([*py, "-m", "reform.cli", "ensemble", "--predictions", str(pred), "--out", str(ens)])
    else:
        pred = runs / "predictions"
        ckpt = art / "checkpoints" if a.level == "infer" else runs / "checkpoints"
        policies = "reference/policies" if a.level == "infer" else str(runs / "policies")
        if a.level == "full":
            cmds.append([*py, "-m", "reform.cli", "size-priors", "--out", str(runs / "size_priors.json")])
            for m in MEMBERS:
                for s in SOURCES:
                    cmds.append([*py, "-m", "reform.cli", "train", "--member", m, "--source", s, "--out", str(ckpt)])
        cmds.append([*py, "-m", "reform.cli", "cache", "--out", str(runs / "patch_cache")])
        priors = str(runs / "size_priors.json") if a.level == "full" else "reference/size_priors.json"
        for m in MEMBERS:
            for s in SOURCES:
                if a.level == "full":
                    cmds.append([*py, "-m", "reform.cli", "learn-policy", "--member", m, "--source", s, "--checkpoints", str(ckpt),
                                 "--cache", str(runs / "patch_cache"), "--priors", priors, "--out", policies])
                variants = ["learned", "uniform_rel"] if m == "open_pmc_clip" else ["learned"]
                cmds.append([*py, "-m", "reform.cli", "predict", "--member", m, "--source", s, "--checkpoints", str(ckpt),
                             "--cache", str(runs / "patch_cache"), "--policies", policies, "--priors", priors,
                             "--out", str(pred), "--variants", *variants])
        ens = pred / "ensemble"
        cmds.append([*py, "-m", "reform.cli", "ensemble", "--predictions", str(pred), "--out", str(ens)])
    ev = runs / f"evaluation_{a.level}"
    priors = str(runs / "size_priors.json") if a.level == "full" else "reference/size_priors.json"
    for m in MEMBERS:
        cmds.append([*py, "-m", "reform.cli", "evaluate", "--model", str(pred / m), "--priors", priors, "--out", str(ev / m)])
    cmds.append([*py, "-m", "reform.cli", "evaluate", "--model", str(ens), "--priors", priors, "--out", str(ev / "ensemble")])
    cmds.append([*py, "-m", "reform.cli", "evaluate", "--model", str(pred / "open_pmc_clip"), "--folder", "uniform_rel",
                 "--priors", priors, "--out", str(ev / "open_pmc_clip_uniform_reliability")])
    cmds.append([*py, "scripts/paper_tables.py", "--results", str(ev), "--out", str(runs / f"paper_{a.level}"), "--check"])
    for c in cmds:
        print("+ " + " ".join(shlex.quote(x) for x in c), flush=True)
        if not a.dry_run:
            r = subprocess.run(c)
            if r.returncode:
                return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
