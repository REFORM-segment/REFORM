# REFORM

**Read-only error-weighted fusion of regional maps for medical vision–language segmentation.**

REFORM segments medical images with frozen medical vision–language models (VLMs) that it only reads, never
modifies: no weight is changed and no gradient enters the VLM. A small trained *plug-in* turns the frozen
image and text features of one image patch into a probability map and a predicted-error map; a
*segmentator* encodes many patches of the image and fuses them into one map by reliability-weighted,
edge-aware inverse reconstruction; a label-free *decision layer* turns the map into a mask. The final model
is an equal-weight ensemble of plug-ins on four frozen VLMs: BiomedCLIP, Open-PMC-CLIP, UniMed-CLIP and
PubMedCLIP.

This repository contains the complete code of the final method, the pinned environment, the released trained
plug-ins and maps, and scripts that regenerate every table and number of the paper.

Released trained plug-ins and maps (CC-BY-NC-4.0): [Hugging Face Hub](https://huggingface.co/REFORM-segment/REFORM)
and [Zenodo, doi:10.5281/zenodo.25025615](https://doi.org/10.5281/zenodo.25025615).

## Results (MedCLIPSeg single-source domain-generalisation benchmark, Dice %)

| | mean over the 10 unseen targets | mean over all 14 test sets |
|---|---|---|
| REFORM (ensemble of four plug-ins) | **79.74** (95 % CI 78.09–81.30) | **82.33** (81.00–83.58) |
| best single plug-in (Open-PMC-CLIP) | 78.57 | 81.21 |
| MedCLIPSeg (published) | 79.02 | 81.90 |

On the same images, REFORM minus a re-run of MedCLIPSeg is +0.73 (90 % CI −0.38 to +1.97) on mean 10 and
+0.44 (−0.39 to +1.33) on mean 14: non-inferior at a 2-point margin, not shown to be better. Per-dataset
values, ablations and sensitivity analyses are in `docs/results.md`.

## Quick start

```bash
git clone https://github.com/REFORM-segment/REFORM.git && cd REFORM
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements/lock-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu   # or lock-cu128.txt on a GPU
pip install -e . --no-deps
pip install -r requirements/figures.txt    # matplotlib, for the figures
pytest -q                                  # 24 tests, CPU, no data needed; includes every number of the paper
```

Reproduce the paper (details and tolerances in `docs/reproducibility.md`):

| level | what is recomputed | needs | time |
|---|---|---|---|
| `python scripts/paper_tables.py --check` | every table, statistic and result number of the paper (476 values) from `reference/` | nothing | 1 min |
| `python scripts/paper_figures.py` | the paper's data figures, from `reference/` | nothing | 1 min |
| `python scripts/data_tables.py --check` | the data appendix (dataset sizes, empty masks, clue shares) | data | 5 min |
| `make reproduce-eval` | ensemble, decision layer, evaluation, tables, from the released maps | data, released maps | ~15 min CPU |
| `make reproduce-infer` | patch cache, prediction with the released plug-ins and patch policies, then the above | data, VLMs, released plug-ins, a GPU | ~8 GPU-hours |
| `make reproduce-full` | training of the 16 plug-ins, patch-policy learning, then the above | data, VLMs, a GPU | ~15 GPU-hours |

```bash
export REFORM_DATA_ROOT=$PWD/data/medclipseg
python scripts/download_data.py            # benchmark data at a pinned revision, sha256-checked
python scripts/download_vlms.py            # the four frozen VLMs at pinned revisions, sha256-checked
python scripts/download_artifacts.py       # trained plug-ins and fused maps (Hugging Face Hub; or Zenodo, see docs/artifacts.md)
make reproduce-eval
```

## Using a trained plug-in

```bash
reform cache   --out runs/patch_cache --datasets CVC300 --splits test
reform predict --member open_pmc_clip --source Kvasir --checkpoints artifacts/checkpoints \
               --cache runs/patch_cache --datasets CVC300 --splits test --out runs/predictions
```

`reform --help` lists every step; `docs/usage.md` explains each command and its outputs.

## Repository layout

| path | content |
|---|---|
| `src/reform/` | the method: data, VLM loading, plug-in, training, patches, fusion, patch policy, prediction, ensemble, decision layer, evaluation, statistics, command line |
| `configs/` | every setting of the method (`reform.yaml`), the ensemble members, pinned VLMs and data, ablation overrides |
| `scripts/` | downloads, reproduction driver, paper tables, duplicate check, MedCLIPSeg re-run kit |
| `reference/` | small result files: per-image Dice, decisions, patch policies, size priors, MedCLIPSeg re-run, expected paper numbers, checksums |
| `docs/` | documentation of every part (start with `docs/index.md`) |
| `tests/` | CPU tests, including a regression test of every paper number |

## Licences

Code: Apache-2.0 (`LICENSE`). Released plug-ins, maps and per-image result files: CC-BY-NC-4.0, because the
benchmark data and the UniMed-CLIP weights are non-commercial (`LICENSE-ARTIFACTS.md`). The benchmark data
are not redistributed. Third-party components: `THIRD_PARTY_NOTICES.md`. What each licence allows for research and
commercial use: `LICENSE-ARTIFACTS.md`.

## Citation

```bibtex
@misc{miri2026reform,
  title  = {{REFORM}: Read-Only Error-Weighted Fusion of Regional Maps for Medical Vision-Language Segmentation},
  author = {Miri, Tahir and Abdullazade, Arhun and Machiraju, Gautam and Koyejo, Sanmi and Lippert, Christoph},
  year   = {2026},
  note   = {Submitted to Medical Imaging with Deep Learning (MIDL) 2027},
  url    = {https://github.com/REFORM-segment/REFORM}
}
```

The same information is in `CITATION.cff`.

## Maintainers

See `MAINTAINERS.md`. Questions and reproduction reports: GitHub issues.
