# REFORM

**Read-Only Error-Weighted Fusion of Regional Maps for Medical Vision–Language Segmentation**

Tahir Miri<sup>1</sup> · Arhun Abdullazade<sup>2</sup> · Gautam Machiraju<sup>3</sup> · Sanmi Koyejo<sup>3,†</sup> · Christoph Lippert<sup>1,4,†</sup>

<sub>1 Hasso Plattner Institute · 2 Middle East Technical University · 3 Stanford University · 4 Hasso Plattner Institute for Digital Health at Mount Sinai, Icahn School of Medicine at Mount Sinai · † Joint senior authorship</sub>

Given a medical image and a sentence, REFORM outlines the described finding. It trains an
external segmentation plug-in on features from a frozen vision–language model (VLM). The
plug-in estimates both foreground probability and prediction error, so overlapping regions
can contribute to the final mask according to their estimated reliability.

[Paper (PDF)](REFORM-paper.pdf) · [Project website](https://reform-segment.github.io/REFORM/) · [Figures and data](docs/figures.html) · [Reproducibility](docs/reproducibility.md) · [Checkpoints and fused maps](docs/artifacts.md)

## How REFORM builds a mask

<p align="center">
  <img src="docs/assets/reform-overview.svg" width="560" alt="Schematic showing overlapping patch predictions feeding error-weighted fusion to produce one relevance map.">
</p>

1. **Read frozen features.** An external plug-in reads intermediate visual tokens and text
   representations to predict a foreground probability and squared-error estimate at each
   patch pixel, plus a text-derived presence score.
2. **Fuse overlapping patches.** A policy selected on source validation data sets the patch
   budget and weighting. Edge-aware reconstruction fits a common relevance map for each
   encoder. When learned reliability is enabled, higher predicted error reduces a vote's weight.
3. **Decide which pixels to keep.** REFORM averages maps and presence scores from BiomedCLIP,
   Open-PMC-CLIP, UniMed-CLIP, and PubMedCLIP. A decision layer applies a presence gate,
   an expected-Dice threshold, and the retained calibration and text rules. The encoder can
   choose a source-style prompt rewrite when it is closer to the source training captions.

[Architecture and equations](docs/figures.html#architecture) · [Method implementation](docs/method.md) · [Encoder setup and feature taps](docs/models.md)

## Benchmark results

REFORM trains on one source dataset per modality and is evaluated on 3,648 images from 14 test
sets in breast ultrasound, colonoscopy, brain MRI, and dermoscopy. The means weight each
dataset equally and are reported as Dice percentages.

| Model | 10 targets | All 14 sets |
| --- | ---: | ---: |
| **REFORM ensemble** | **79.74** [78.09, 81.30] | **82.33** [81.00, 83.58] |
| Open-PMC-CLIP plug-in | 78.57 | 81.21 |
| Ensemble without count or location rules | 78.93 | 81.66 |
| MedCLIPSeg (published) | 79.02 | 81.90 |

Brackets give 95% confidence intervals for the ensemble's absolute scores. The plot below
shows paired differences against the MedCLIPSeg re-run on the same test images. Both primary
90% intervals clear the post hoc −2 Dice-point non-inferiority margin and include zero.

<p align="center">
  <a href="docs/assets/evidence/paired-dice.svg"><img src="docs/assets/evidence/paired-dice-compact.svg" width="560" alt="REFORM minus the MedCLIPSeg re-run, with 90% confidence intervals: 10 targets +0.73 [−0.38, +1.97], all test sets +0.44 [−0.39, +1.33], excluding CVC-300 −0.08 [−1.26, +1.22], and excluding source overlaps +0.74 [−0.40, +1.90]."></a>
</p>

The target-only sensitivity analyses exclude CVC-300 in one comparison and exact or near copies of
source training or validation images in the other. Breast ultrasound and colonoscopy prompts
contain count, size, and location clues derived from reference masks. Earlier test results
informed some design choices. The intervals reflect test-image sampling with one training seed
per method.

[Dataset-level scores](docs/figures.html#benchmark) · [Benchmark CSV](docs/assets/benchmark.csv) · [Evaluation and sensitivity analyses](docs/evaluation-and-statistics.md) · [Ablations](docs/ablations.md)

### A Kvasir-SEG test example

<p align="center">
  <img src="docs/assets/figures/figure-03-kvasir-medclipseg.webp" width="45%" alt="MedCLIPSeg re-run on the Kvasir-SEG image. The green mask covers part of the red reference outline. Dice 0.51.">
  <img src="docs/assets/figures/figure-03-kvasir-reform.webp" width="45%" alt="REFORM ensemble on the same image. The green mask covers more of the reference area on the right. Dice 0.71.">
</p>

**Left** MedCLIPSeg re-run, Dice 0.51. **Right** REFORM ensemble, Dice 0.71. Red outlines
mark the reference and green marks the prediction. Figure 3 shows the Kvasir-SEG test image
with the largest Dice gain for REFORM. Across all 100 Kvasir-SEG test images, mean Dice
was 90.14% for the MedCLIPSeg re-run and 89.75% for REFORM. The display obscures
acquisition text. [Kvasir-SEG, Jha et al.](https://doi.org/10.1007/978-3-030-37734-2_37) · [Image provenance and reuse](docs/assets/figures/README.md)

## Reproduce the results

This CPU setup checks the committed results without downloading the benchmark or VLM
weights. Use Python 3.12 and run the remaining commands from the repository root.

~~~bash
git clone https://github.com/REFORM-segment/REFORM.git
cd REFORM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/lock-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python scripts/paper_tables.py --check
~~~

The table script recomputes and checks 474 values against the manuscript's printed results.
It writes `results/paper/paper_numbers.json` and `results/paper/paper_tables.md`. To redraw
the data figures and run the test suite, install the figure and test dependencies.

~~~bash
python -m pip install -r requirements/figures.txt pytest==9.2.0
python scripts/paper_figures.py
python -m pytest -q
~~~

| Command | Recomputes | Additional inputs |
| --- | --- | --- |
| `python scripts/data_tables.py --check` | Checked dataset counts and prompt statistics | Benchmark data |
| `python scripts/reproduce.py eval` | Ensemble maps, decision rules, per-image Dice and tables | Benchmark data and released fused maps |
| `python scripts/reproduce.py infer` | Patch cache, prediction, fusion and evaluation | Benchmark data, pinned VLMs, released plug-ins and a GPU |
| `python scripts/reproduce.py full` | Plug-in training, patch-policy search, prediction and evaluation | Benchmark data, pinned VLMs and a GPU |

The [reproducibility guide](docs/reproducibility.md) gives download commands, verification
coverage, and expected variation. See [installation](docs/installation.md) for PowerShell,
CUDA 12.8, and Docker.

## Run a trained plug-in

In the installed environment, the following example writes CVC-300 probability maps with the
Open-PMC-CLIP plug-in trained on Kvasir-SEG. It fetches both datasets because prompt selection
compares each test prompt with the source training captions. CUDA is used if available.

~~~bash
export REFORM_DATA_ROOT="$PWD/data/medclipseg"
python scripts/download_data.py --datasets Kvasir CVC300
python scripts/download_vlms.py
python scripts/download_artifacts.py --what checkpoints
reform cache --datasets CVC300 --splits test --out runs/patch_cache
reform predict --member open_pmc_clip --source Kvasir --datasets CVC300 --splits test \
  --checkpoints artifacts/checkpoints --cache runs/patch_cache --out runs/predictions
~~~

The maps and prediction CSV are written under
`runs/predictions/open_pmc_clip/Kvasir/learned/CVC300_test/`. See the
[artifact guide](docs/artifacts.md) for a local checkpoint archive and the
[decision guide](docs/decision-and-ensemble.md) for mask generation.

## Repository guide

| Path | Contents |
| --- | --- |
| [`src/reform/`](src/reform/) | Encoders, plug-ins, training, patch fusion, decision layer, and evaluation |
| [`configs/`](configs/) | Model and benchmark pins, method settings, and ablation overrides |
| [`scripts/`](scripts/) | Downloads, reproduction workflows, and figure and table generation |
| [`reference/`](reference/) | Per-image Dice, released patch policies, validation choices, checksums, and expected values |
| [`docs/`](docs/index.md) | Technical documentation and [project-site preview instructions](docs/project-site.md) |
| [`tests/`](tests/) | CPU tests for components, reference numbers, and figures |

## Citation and licences

Use this entry to cite the [REFORM preprint](REFORM-paper.pdf). The repository also provides
[software citation metadata](CITATION.cff).

~~~bibtex
@unpublished{miri2026reform,
  author = {Miri, Tahir and Abdullazade, Arhun and Machiraju, Gautam and
            Koyejo, Sanmi and Lippert, Christoph},
  title  = {{REFORM}: Read-Only Error-Weighted Fusion of Regional Maps
            for Medical Vision--Language Segmentation},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/REFORM-segment/REFORM/blob/main/REFORM-paper.pdf}
}
~~~

Code is [Apache-2.0](LICENSE). Trained plug-ins, fused maps, and per-image benchmark results
are [CC BY-NC 4.0](LICENSE-ARTIFACTS.md). The [artifact guide](docs/artifacts.md) lists
archive locations and checksum instructions. The [benchmark data](docs/data.md) come from
the upstream distribution. See [third-party notices](THIRD_PARTY_NOTICES.md) and
[maintainers](MAINTAINERS.md) for component licences and project contacts.
