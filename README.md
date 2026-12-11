# REFORM

**Read-Only Error-Weighted Fusion of Regional Maps for Medical Vision–Language Segmentation**

Tahir Miri<sup>1</sup> · Arhun Abdullazade<sup>2</sup> · Gautam Machiraju<sup>3</sup> · Sanmi Koyejo<sup>3,†</sup> · Christoph Lippert<sup>1,4,†</sup>

<sup>1</sup> Hasso Plattner Institute · <sup>2</sup> Middle East Technical University · <sup>3</sup> Stanford University<br>
<sup>4</sup> Hasso Plattner Institute for Digital Health at Mount Sinai, Icahn School of Medicine at Mount Sinai · † Joint senior authorship

Given a medical image and a sentence, REFORM segments the described finding. It reads
intermediate features from frozen medical vision–language models (VLMs) and trains the
segmentation plug-ins outside the encoders. The plug-ins estimate foreground probabilities
and prediction error on overlapping crops. REFORM fuses those predictions into relevance maps
and uses them to select a mask.

[Paper (PDF)](REFORM-paper.pdf) · [Project website](https://reform-segment.github.io/REFORM/) · [Research tables](https://reform-segment.github.io/REFORM/#paper-tables)<br>
[Check results on CPU](#reproduce-the-results) · [Evaluate released maps](docs/reproducibility.md#evaluate-from-fused-maps) · [Run the CVC-300 example](#run-a-trained-plug-in) · [Checkpoints and fused maps](docs/artifacts.md)

## How REFORM builds a mask

<p align="center">
  <a href="docs/assets/figures/figure-01-method.webp"><img src="docs/assets/figures/figure-01-method.webp" alt="REFORM pipeline from a medical image and text prompt to a segmentation mask. Plug-ins use frozen features to estimate foreground probability and error on overlapping patches. Four encoders' fused relevance maps feed the final mask decision."></a>
</p>

1. **Read frozen features.** Each plug-in takes intermediate image tokens and text features
   from its encoder. The encoder’s text similarity scores determine whether to use the
   original prompt or a source-style rewrite.
2. **Fuse overlapping predictions.** A policy selected on source validation data sets the
   patch budget and weighting. The plug-in estimates foreground probability and squared
   error per patch pixel. Edge-aware reconstruction fits a relevance map per encoder, and
   learned reliability can down-weight predictions with higher estimated error.
3. **Produce the mask.** REFORM averages maps and text-based presence scores from BiomedCLIP,
   Open-PMC-CLIP, UniMed-CLIP, and PubMedCLIP. It applies a presence gate, an expected-Dice
   threshold, and the selected calibration and text rules. The ensemble’s final rules use
   the original sentence.

[Architecture and equations](https://reform-segment.github.io/REFORM/#architecture) · [Method implementation](docs/method.md) · [Encoder setup and feature taps](docs/models.md)

## Benchmark results

REFORM follows the [MedCLIPSeg benchmark protocol](docs/data.md), with one training and
validation source per modality. Evaluation covers four source test splits and ten target
datasets, totaling **3,648 images** across breast ultrasound, colonoscopy, brain MRI, and
dermoscopy. The table reports mean Dice (%) with equal weight per dataset.

| Model | 10 targets | All 14 sets |
| --- | ---: | ---: |
| **REFORM ensemble** | **79.74** | **82.33** |
| Open-PMC-CLIP plug-in | 78.57 | 81.21 |
| Ensemble with count and location rules off | 78.93 | 81.66 |
| MedCLIPSeg (published) | 79.02 | 81.90 |

The ensemble’s absolute scores have 95% confidence intervals of 78.09–81.30 across targets
and 81.00–83.58 across all sets. The paired analysis compares the four-encoder ensemble with
a MedCLIPSeg re-run that inserts adapters into one frozen UniMed-CLIP encoder. Both use the
same test images. The mean differences were +0.73 Dice points on targets and +0.44 across
all sets. Both 90% intervals lie above the post hoc −2-point non-inferiority margin and span zero.

<p align="center">
  <a href="https://reform-segment.github.io/REFORM/assets/evidence/paired-dice.svg"><img src="docs/assets/evidence/paired-dice-compact.svg" width="360" alt="REFORM minus the MedCLIPSeg re-run, with 90% confidence intervals: 10 targets +0.73 [−0.38, +1.97], all test sets +0.44 [−0.39, +1.33], excluding CVC-300 −0.08 [−1.26, +1.22], and excluding source overlaps +0.74 [−0.40, +1.90]."></a>
</p>

**How to interpret the comparison.** Published target scores favour MedCLIPSeg on all three
shared encoders. The paired intervals reflect test-image sampling for one training seed per
method, and earlier test results informed some design choices.

**Data and prompt effects.** CVC-300 shares 54 of its 60 test images with CVC-ColonDB. Breast
ultrasound and colonoscopy prompts contain clues derived from reference masks, and the parser
drew on target-dataset training sentences. The ablation with count and location rules off still
uses the supplied prompts, presence gate, and calibration.

[All benchmark scores](https://reform-segment.github.io/REFORM/#benchmark) · [Same-encoder comparison](https://reform-segment.github.io/REFORM/#same-encoder) · [Benchmark CSV](docs/assets/benchmark.csv) · [Evaluation and sensitivity analyses](docs/evaluation-and-statistics.md) · [Ablations](docs/ablations.md)

### A Kvasir-SEG test example

<p align="center">
  <img src="docs/assets/figures/figure-03-kvasir-medclipseg.webp" width="45%" alt="MedCLIPSeg re-run on the Kvasir-SEG image. The green mask covers part of the red reference outline. Dice 0.51.">
  <img src="docs/assets/figures/figure-03-kvasir-reform.webp" width="45%" alt="REFORM ensemble on the same image. The green mask covers more of the reference area on the right. Dice 0.71.">
</p>

The MedCLIPSeg re-run (left) scored 0.51 Dice and the REFORM ensemble (right) scored 0.71.
Red marks the reference outline and green marks the prediction. Figure 3 selects the Kvasir-SEG source-test
image with the largest Dice gain for REFORM. Across all 100 images in that split, mean Dice was
90.14% for the re-run and 89.75% for REFORM. The images mask acquisition text.
[All qualitative comparisons](https://reform-segment.github.io/REFORM/#qualitative) · [Kvasir-SEG, Jha et al.](https://doi.org/10.1007/978-3-030-37734-2_37) · [Image provenance and reuse](docs/assets/figures/README.md)

## Reproduce the results

Start here to verify the reported numbers using the committed records. The CPU check needs
Python 3.12. It uses the archived per-image scores and requires no dataset or model downloads.

~~~bash
git clone https://github.com/REFORM-segment/REFORM.git
cd REFORM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/lock-cpu.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python scripts/paper_tables.py --check
~~~

The table script checks 474 manuscript values at the recorded precision and writes
`results/paper/paper_numbers.json` and `results/paper/paper_tables.md`. Install the figure
and test dependencies to redraw the data figures and run the suite used by CPU CI.

~~~bash
python -m pip install -r requirements/figures.txt pytest==9.2.0
python scripts/paper_figures.py
python -m pytest -q
~~~

- **Check the data appendix** with `python scripts/data_tables.py --check`. It uses the benchmark
  data to recompute dataset counts and the released parser’s prompt statistics.
- **Evaluate the released maps** with `python scripts/reproduce.py eval`. It uses the benchmark
  data and fused maps to rebuild the ensemble, fit decision rules, and recompute Dice and tables.
- **Run inference** with `python scripts/reproduce.py infer`. It uses the benchmark data, pinned
  VLMs, released plug-ins, and a GPU to cache patches, predict, fuse, and evaluate.
- **Retrain and evaluate** with `python scripts/reproduce.py full`. It uses the benchmark data,
  pinned VLMs, and a GPU to train the plug-ins, learn patch policies, and evaluate the predictions.

Each pipeline level has its own download requirements. The [reproducibility guide](docs/reproducibility.md)
lists the release checks, which manuscript values require different inputs, and what
variation to expect from a fresh run. [Installation](docs/installation.md) covers
PowerShell, CUDA 12.8, and Docker.

## Run a trained plug-in

This example writes CVC-300 probability maps with the Open-PMC-CLIP plug-in trained on
Kvasir-SEG. It fetches both datasets because prompt selection compares each test prompt with
the source training captions. The CPU lock above runs inference on CPU. For GPU inference, use
the [CUDA 12.8 lock](docs/installation.md) in a separate environment.

~~~bash
export REFORM_DATA_ROOT="$PWD/data/medclipseg"
python scripts/download_data.py --datasets Kvasir CVC300
python scripts/download_vlms.py
python scripts/download_artifacts.py --what checkpoints
reform cache --datasets CVC300 --splits test --out runs/patch_cache
reform predict --member open_pmc_clip --source Kvasir \
  --datasets CVC300 --splits test \
  --checkpoints artifacts/checkpoints --cache runs/patch_cache \
  --out runs/predictions
~~~

Add `--limit 3` to `reform predict` for a three-image smoke test. Outputs under
`runs/predictions/open_pmc_clip/Kvasir/learned/CVC300_test/` include probability PNGs and
`predictions.csv`. The `learned` directory names the default variant. The released
Open-PMC-CLIP policy for Kvasir-SEG uses uniform reliability. The [artifact guide](docs/artifacts.md)
covers local archives and checksums. The [decision guide](docs/decision-and-ensemble.md)
explains how to turn probabilities into binary masks.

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

Code is [Apache-2.0](LICENSE). Released plug-ins, fused maps, and per-image benchmark results
are [CC BY-NC 4.0](LICENSE-ARTIFACTS.md). The [benchmark datasets](docs/data.md) and frozen
encoders retain their source terms. See [third-party notices](THIRD_PARTY_NOTICES.md),
[contributing](CONTRIBUTING.md), and [maintainers](MAINTAINERS.md) for licences, changes,
and project contacts.
