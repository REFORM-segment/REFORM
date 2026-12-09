# Maintenance

## Principles

* `v1.0.0` is the version of the paper. Its tag, its released files and `reference/` are never changed.
* Any change that could alter a number must keep `pytest` green, including `tests/test_reference.py` (all paper
  numbers) and, for changes to the method code, the level-1 reproduction (`python scripts/reproduce.py eval`).
* Arhun Abdullazade maintains the repository: he reviews and merges every change and answers issues
  (`.github/CODEOWNERS` requests his review on every pull request). Changes to `main` go through pull requests, for
  everyone including the organisation owners, and are merged only when the CPU tests pass.

## Releases

Semantic versioning. Record every change in `CHANGELOG.md`. For a release: update the version in `pyproject.toml`
and `src/reform/__init__.py`, tag `vX.Y.Z`, create a GitHub release (Zenodo archives it automatically). New trained
files get new archive names and checksums; never overwrite released files.

When the paper is published, change `preferred-citation` in `CITATION.cff` (type `conference-paper`, venue,
year) and the BibTeX entry in `README.md` to the published version.

## Updating dependencies

The lock files pin the environment in which every result was verified; do not update them for convenience. If an
update is necessary (security fix, a platform that no longer installs the old versions):

1. create a fresh environment with the new versions and regenerate the lock file (`pip freeze`);
2. run `pytest -q` and `python scripts/reproduce.py eval`; level 1 must still match exactly; with the data and the
   released maps, also `python scripts/data_tables.py --check` and `python scripts/rankdice_check.py --check`; and
   redraw the figures (`make paper-figures`, `scripts/qualitative_panel.py`) and compare them with the previous
   release (a newer matplotlib may move single pixels; `requirements/figures.txt` pins the version of the paper);
3. if a GPU is available, run `python scripts/reproduce.py infer` and compare the means with the paper (tolerances in
   `reproducibility.md`);
4. record the new versions and the verification in `CHANGELOG.md`.

## Pinned external resources

| resource | pin | where |
|---|---|---|
| benchmark data | revision + sha256 per zip | `configs/data.yaml` |
| four VLMs and BiomedBERT | revision + sha256 | `configs/vlms.yaml` |
| MedCLIPSeg code and checkpoints | commit `31d2220`, revision `69bfb8fbdb` + sha256 | `scripts/medclipseg_rerun/` |
| released REFORM files | sha256 | `reference/artifacts_sha256.txt` |

If an upstream file disappears, the archived copy of the released REFORM files on Zenodo remains; for the data and
the VLMs, keep a private copy of the pinned files and verify it against the sha256 values above.
