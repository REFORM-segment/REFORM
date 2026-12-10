# REFORM

**Read-Only Error-Weighted Fusion of Regional Maps for Medical Vision–Language Segmentation**

Tahir Miri · Arhun Abdullazade · Gautam Machiraju · Sanmi Koyejo · Christoph Lippert

[Project website source](docs/index.html) · [Documentation](docs/index.md) · [Reproducibility](docs/reproducibility.md) · [Checkpoints and fused maps](docs/artifacts.md)

REFORM segments the finding described by a sentence in a medical image. It reads intermediate
features from a frozen vision–language model (VLM) and trains a separate segmentation plug-in.
The plug-in estimates where the finding is and where its own patch-level predictions are likely to
err. Those error estimates can inform how REFORM reconciles overlapping predictions before
producing a mask. This lets a shared encoder support segmentation without learned changes to
the encoder.

![Schematic of overlapping patch predictions combined into one relevance map. Higher predicted error reduces a patch pixel's contribution when learned reliability is used.](docs/assets/reform-overview.svg)

## How it works

1. **Read frozen features.** For each image patch and its sentence, REFORM reads intermediate
   visual tokens and text representations. An external plug-in predicts a foreground
   probability map, a pixel-wise squared-error estimate, and a text-derived presence score.
2. **Reconstruct one map per encoder.** A source-validation policy selects the patches and their
   weighting. Edge-aware reconstruction brings overlapping patch maps into a common image
   grid. When the policy uses learned reliability, votes with higher predicted error get less weight.
3. **Turn the ensemble map into a mask.** The final system averages maps and presence scores
   from BiomedCLIP, Open-PMC-CLIP, UniMed-CLIP, and PubMedCLIP. A decision layer uses a
   per-image expected-Dice threshold, a presence gate, and the retained calibration and text
   rules. The prompt can be rewritten in source-dataset style when the encoder finds the
   rewrite closer to the source training captions.

The [method guide](docs/method.md) maps the paper's equations to the implementation. The
[encoder guide](docs/models.md) explains the feature taps, pinned weights, and deterministic
position-embedding resampling used for the 352-pixel input.

## Benchmark results

The MedCLIPSeg protocol trains on one source dataset per modality and tests on its source test
split and other datasets of the same modality. The REFORM evaluation covers breast ultrasound,
colonoscopy, brain MRI, and dermoscopy, with 3,648 images across 14 test sets. Each result below
averages dataset-level Dice scores with equal weight.

| Model | 10 target datasets, Dice (%) | All 14 test sets, Dice (%) |
| --- | ---: | ---: |
| **REFORM, four-VLM ensemble** | **79.74** [78.09, 81.30] | **82.33** [81.00, 83.58] |
| REFORM, Open-PMC-CLIP member | 78.57 | 81.21 |
| REFORM ensemble without count and location rules | 78.93 | 81.66 |
| MedCLIPSeg, published | 79.02 | 81.90 |

Brackets give the ensemble's 95% confidence intervals, with test images resampled within
each dataset. The separate comparison against a re-run of MedCLIPSeg on the same images gives
+0.73 Dice points (90% CI [−0.38, +1.97]) on the 10 targets and +0.44
([−0.39, +1.33]) on all 14 sets. Both intervals clear the post hoc −2-point
non-inferiority margin and cross zero.

Breast ultrasound and colonoscopy prompts contain count, size, and location clues derived from
reference masks. The study used one training seed per method and reused the test sets during
development. The benchmark also contains duplicate images. These conditions limit how far the
aggregate result can generalise. [Figures and data](docs/figures.html) ·
[Benchmark scores CSV](docs/assets/benchmark.csv) · [Per-dataset results](docs/results.md) ·
[Evaluation and sensitivity analyses](docs/evaluation-and-statistics.md) ·
[Ablations](docs/ablations.md)

## Reproduce the results

Start from the repository root with Python 3.12. This CPU setup checks the committed
results without downloading the benchmark or VLM weights.

~~~bash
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
coverage, and expected variation. See [installation](docs/installation.md) for the CUDA
12.8 and Docker environments.

## Run a trained plug-in

In the installed environment, the following example writes CVC-300 probability maps with the
Open-PMC-CLIP plug-in trained on Kvasir-SEG. It fetches both datasets because prompt selection
compares each test prompt with the source training captions.

~~~bash
export REFORM_DATA_ROOT="$PWD/data/medclipseg"
python scripts/download_data.py --datasets Kvasir CVC300
python scripts/download_vlms.py
python scripts/download_artifacts.py --what checkpoints
reform cache --datasets CVC300 --splits test --out runs/patch_cache
reform predict --member open_pmc_clip --source Kvasir --datasets CVC300 --splits test \
  --checkpoints artifacts/checkpoints --cache runs/patch_cache --out runs/predictions
~~~

See the [command reference](docs/usage.md) for the output layout and the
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

The [citation metadata](CITATION.cff) records the software and its associated unpublished
manuscript.

~~~bibtex
@misc{miri2026reform,
  title  = {{REFORM}: Read-Only Error-Weighted Fusion of Regional Maps for Medical Vision-Language Segmentation},
  author = {Miri, Tahir and Abdullazade, Arhun and Machiraju, Gautam and Koyejo, Sanmi and Lippert, Christoph},
  year   = {2026},
  url    = {https://github.com/REFORM-segment/REFORM}
}
~~~

Code is [Apache-2.0](LICENSE). Trained plug-ins, fused maps, and per-image benchmark results
are [CC BY-NC 4.0](LICENSE-ARTIFACTS.md). The artifact destinations are
[Hugging Face](https://huggingface.co/REFORM-segment/REFORM) and
[Zenodo](https://doi.org/10.5281/zenodo.25025615). The [benchmark data](docs/data.md) come
from the upstream distribution. See [third-party notices](THIRD_PARTY_NOTICES.md) and
[maintainers](MAINTAINERS.md) for component licences and project contacts.
