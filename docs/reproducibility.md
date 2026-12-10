# Reproducibility

Run the commands from the repository root after [installing the Python 3.12 environment](installation.md).
Choose the least expensive starting point that exercises the part of the pipeline you want to check.

## Levels

| Level | Command | Recomputes | Additional inputs |
| --- | --- | --- | --- |
| 0 | `python scripts/paper_tables.py --check` | 474 checked results and statistics from committed per-image scores and archived results | None |
| 1 | `python scripts/reproduce.py eval` | Ensemble from the member maps, validation decisions, and Dice on all 3,648 test images | Benchmark data and released fused maps |
| 2 | `python scripts/reproduce.py infer` | Patch cache, inference with 16 released plug-ins and their policies, and level 1 evaluation | Benchmark data, pinned VLMs, released checkpoints, and a GPU |
| 3 | `python scripts/reproduce.py full` | Size priors, training of 16 plug-ins, patch-policy learning, inference, and evaluation | Benchmark data, pinned VLMs, and a GPU |

### Check results and redraw figures

~~~bash
python scripts/paper_tables.py --check
python -m pip install -r requirements/figures.txt
python scripts/paper_figures.py
~~~

The table check compares against [the manuscript values](../reference/expected_numbers.json) at
the recorded precision. It writes `paper_numbers.json` and `paper_tables.md` to `results/paper/`.
The figure script writes to `results/paper/figures/`. The committed inputs and the scope of each
script are documented in the [reference-file guide](../reference/README.md) and
[coverage table](#coverage-of-the-paper).

### Evaluate from fused maps

~~~bash
export REFORM_DATA_ROOT="$PWD/data/medclipseg"
python scripts/download_data.py
python scripts/download_artifacts.py --what predictions
python scripts/reproduce.py eval
~~~

The evaluator uses source validation masks to derive decision rules and uses test masks to
score predictions. It writes per-model outputs under `runs/evaluation_eval/` and checks
the resulting tables under `runs/paper_eval/` against the printed values. The CLI and downloader
both use `data/medclipseg` when `REFORM_DATA_ROOT` is unset. See
[benchmark layout](data.md) for the data path and PowerShell syntax, and
[artifact downloads](artifacts.md) for checksums and local archives.

### Recompute maps or train from scratch

In the [GPU environment](installation.md), prepare the [benchmark data](data.md) and
fetch the pinned encoders. To use the existing plug-ins, fetch the checkpoint archive and
run inference.

~~~bash
python scripts/download_vlms.py
python scripts/download_artifacts.py --what checkpoints
python scripts/reproduce.py infer --runs runs/inference
~~~

To train new plug-ins and search for their patch policies, run `full` after preparing the
benchmark and encoders. Each command uses its own output directory so the runs can be compared.

~~~bash
python scripts/reproduce.py full --runs runs/retraining
~~~

Add `--dry-run` to any `reproduce.py` invocation to print the command sequence. Every
sequence ends with the same strict table check. The `infer` and `full` runs can produce small
differences and return a mismatch after writing summaries to their `paper_infer/` or
`paper_full/` subdirectories. Review the individual differences using the
[known sources of variation](#known-sources-of-variation).

## What was verified for this release

This repository is a reorganisation of the code that produced the paper's results. Before release, it was
checked against that code and against the stored results, on CPU, with the environment of
`requirements/lock-cpu.txt`:

| check | result |
|---|---|
| Ensemble maps rebuilt from the four members' maps | 5,237 of 5,237 maps byte-identical |
| Decision layer and Dice of the final ensemble | 10,944 of 10,944 per-image values identical; all decisions identical (calibration coefficients equal to 1e-15) |
| Decision layer and Dice of the four plug-ins and the reliability ablation | 5 x 14,592 per-image values identical |
| Checked manuscript results from committed result files | 474 of 474 matched at the recorded precision |
| Data figures of the paper (`scripts/paper_figures.py`) | all six pixel-identical to the paper's figures (rendered at 150 dpi) |
| Qualitative figure (`scripts/qualitative_panel.py`) | pixel-identical; every shown mask reproduces its stored per-image Dice |
| Data appendix (`scripts/data_tables.py`) | 99 of 99 checked values identical; deviations listed below |
| Expected-Dice cut against exact RankDice (`scripts/rankdice_check.py`, released ensemble maps) | 561 of 568 maps with the same mask size, at most 0.10 Dice points of expected loss: as in the paper |
| Data loading, text parsing and rewriting, word and clue dropout (all 19,429 samples, 2,389 sentences) | identical to the original code |
| Patch supersets, budgets, patch cache | identical to the original code and to the cache built on the GPU hosts (UDIAT and BUID test sets) |
| Training augmentation, training samples, plug-in initialisation, loss | identical to the original code |
| Frozen encoders (parameters, image and text features) and plug-in outputs, 4 VLMs, best and last checkpoints | bit-identical to the original code |
| Patch encoding and fusion of complete images (learned and uniform reliability) | bit-identical to the original code |
| Patch-policy learning (choice and all FIT/CHECK scores, best and last heads) | identical to the original code |
| VLM weights | the encoder fingerprints recorded during training are reproduced (see `models.md`) |
| Duplicate check | `reference/duplicate_pairs.csv` reproduced exactly |
| Released checkpoints | every tensor identical to the checkpoints that produced the results |
| `reform cache` + `reform predict` on CPU with a released plug-in and its policy (Open-PMC-CLIP, 3 UDIAT test images) | same prompt choice and patch count; presence within 1e-7; maps within 1/255 of the stored GPU maps |

Not re-run for this release: training and prediction on a GPU with this code. The equivalence of training and
prediction was established component by component on CPU, as listed above.

## Coverage of the paper

| part of the paper | regenerated by | inputs |
|---|---|---|
| Table 1, main-results statistics, decision-layer and patch-policy tables, single-model results, ablations, paired comparison, Holm correction, sensitivity analyses, and archived results from the development appendices | `python scripts/paper_tables.py --check` | `reference/` (no benchmark download or GPU) |
| Figures: the three facts (a-c), the development path, the input-size, plug-in-size and ablation training curves, the training times | `python scripts/paper_figures.py` | `reference/` |
| Qualitative figure | `python scripts/qualitative_panel.py` | benchmark data, released maps, MedCLIPSeg's masks from its re-run (`scripts/medclipseg_rerun`, GPU) |
| Data appendix: datasets table (test, empty, train and validation counts, image sizes) and clue table | `python scripts/data_tables.py --check` | benchmark data |
| Expected-Dice cut against exact RankDice (Appendix A) | `python scripts/rankdice_check.py --check` | released ensemble maps |
| Settings stated in the text (architecture, training, segmentator, decision layer) | `configs/reform.yaml`, `configs/members.yaml` | see `configuration.md` |
| Method figures (overview, plug-in) | drawings, not generated from data | - |

Figures need `pip install -r requirements/figures.txt` (matplotlib 3.10.9, the version that drew them). The
paper's figure of the count and location rules draws three bootstraps from one random stream (final ensemble,
ensemble without the rules, their paired difference); `scripts/paper_tables.py` replays that order, which is why its
paired interval of the rules (+0.53 to +1.08 on mean 10) differs in the last digit from `reform.stats.paired_rows`
with a fresh stream (+0.53 to +1.10).

### Values of the paper that are not regenerated

* **Datasets as the resampling unit, mean 10: [-2.0, +3.5].** Computed in an independent re-analysis outside this
  repository. `scripts/paper_tables.py` gives a t interval of [-2.15, +3.61] and a random-effects (DerSimonian-Laird,
  Hartung-Knapp) interval of [-2.02, +3.63].
* **Median long side of BUSBRA, BUID, UDIAT and BTMRI** (paper 405, 560, 524, 512 px). The paper's values are
  medians of 30 randomly drawn training images (seed not recorded); over all training images they are 385, 584, 518
  and 442 px. The other ten datasets agree.
* **Some clue shares of the clue table** (shape and colour for Kvasir, the colonoscopy targets and ISIC; shape for
  BUSI; colour for BTMRI; the lower count bound of the colonoscopy targets). The paper's values come from an earlier
  keyword count whose word lists were not kept; `scripts/data_tables.py` counts what REFORM's sentence parser finds,
  which recognises more shape and colour words. Both values are listed in `reference/expected_numbers.json`
  (`data_not_reproduced`).
* **Quotations of other work**, which are not results of this repository: MedCLIPSeg's prompt-quality and backbone
  results (its Tables 4 and 5; the backbone values used for the same-VLM comparison are in
  `reference/published_medclipseg_table5.json`), its trainable parameters, training recipe and number of stochastic
  passes, and the figures cited in the introduction.
* **Statements about the project's history**: earlier exploratory work on 23 Kvasir-SEG test images, and the reuse
  of the test sets during development (disclosures in the paper).

## Known sources of variation

1. **Half precision and kernel choice on GPUs.** Training uses float16 autocast and `cudnn.benchmark`; prediction
   uses float16 autocast. Repeating a prediction on another GPU changed stored map values by at most 2/255 in the
   original runs. Expect level 2 to agree with the paper to within a few hundredths of a Dice point on the means.
2. **One training seed.** Every plug-in was trained once (seed 0), and repeating GPU training can produce different
   plug-ins. The image-bootstrap intervals reflect test-image sampling for these checkpoints. Repeated training
   can move individual dataset results more than the means.
3. **SLIC on different CPUs.** On one host CPU type, SLIC produced different superpixels for a few images
   (brain-MRI validation and BRISC test sets). This changes patch boxes and the superpixel term for those images.
   Compare `reform cache --check` with `reference/cache_sha256.json`; the released patch policies were learned with
   the reference cache.
4. **Position embeddings resampled on CPU vs GPU.** BiomedCLIP, Open-PMC-CLIP and PubMedCLIP resample their position
   embeddings to 352 px on the device they are loaded on; bicubic resampling on CPU and GPU differs in the last bits.
   Prediction on CPU therefore differs slightly from prediction on a GPU (by at most 1/255 in the maps of the check
   above).
5. **MedCLIPSeg re-run.** MedCLIPSeg averages 30 stochastic forward passes with a fixed seed; other GPU types may
   change per-image values in the last digit.

## Compute of the original runs (RTX 4090, ≥ 12 CPU cores per GPU)

| step | time |
|---|---|
| training, one plug-in | 2-11 min (16 plug-ins ≈ 2 GPU-hours) |
| patch-policy learning, one (VLM, source) | ≈ 10 min (16 ≈ 3 GPU-hours) |
| prediction, one (VLM, source), validation and test | ≈ 20-90 min, CPU-bound (16 ≈ 6-8 GPU-hours) |
| patch cache, all datasets | ≈ 15 min on 16 CPU cores |
| evaluation of one model, all test sets | ≈ 2 min on 12 CPU cores |

Summed over the four members, the ensemble encodes about 92 (breast ultrasound), 156 (colonoscopy), 295 (brain MRI)
and 203 (dermoscopy) patches per image (means on the source-validation images of the policy search; on the test
images 93, 155, 296 and 203), i.e. as many frozen-VLM forward passes, plus one fusion solve per member.

## Environment

Python 3.12; exact package versions in `requirements/lock-*.txt` (torch 2.8.0; CUDA 12.8 on GPUs). The original GPU
runs used torch 2.8.0 + CUDA 12.8 with the same versions of open_clip, transformers, timm and scikit-learn; numpy and
OpenCV were not recorded there. All level-0 and level-1 results are identical under the locked versions.
