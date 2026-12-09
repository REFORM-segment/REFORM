# Reproducibility

## Levels

| level | command | recomputed | expected agreement |
|---|---|---|---|
| 0 | `python scripts/paper_tables.py --check` | every table, statistic and key number of the paper from the per-image results in `reference/` | exact (416 values) |
| 1 | `python scripts/reproduce.py eval` | ensemble from the released member maps, decision layer on validation maps, Dice of all 3,648 test images, then level 0 | exact |
| 2 | `python scripts/reproduce.py infer` | patch cache, prediction of the 16 released plug-ins with the released patch policies, then level 1 | within the GPU tolerances below |
| 3 | `python scripts/reproduce.py full` | size priors, training of the 16 plug-ins, patch-policy learning, then level 2 | within the training variation below |

Each level ends with the automatic check against the paper. Level 1 needs the data and the released maps
(`scripts/download_data.py`, `scripts/download_artifacts.py --what predictions`); levels 2 and 3 also the VLMs
(`scripts/download_vlms.py`) and a GPU.

## What was verified for this release

This repository is a reorganisation of the code that produced the paper's results. Before release, it was
checked against that code and against the stored results, on CPU, with the environment of
`requirements/lock-cpu.txt`:

| check | result |
|---|---|
| Ensemble maps rebuilt from the four members' maps | 5,237 of 5,237 maps byte-identical |
| Decision layer and Dice of the final ensemble | 10,944 of 10,944 per-image values identical; all decisions identical (calibration coefficients equal to 1e-15) |
| Decision layer and Dice of the four plug-ins and the reliability ablation | 5 x 14,592 per-image values identical |
| Every number of the paper from the result files | 416 of 416 identical (one further value came from an external analysis, see `evaluation-and-statistics.md`) |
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

## Known sources of variation

1. **Half precision and kernel choice on GPUs.** Training uses float16 autocast and `cudnn.benchmark`; prediction
   uses float16 autocast. Repeating a prediction on another GPU changed stored map values by at most 2/255 in the
   original runs. Expect level 2 to agree with the paper to within a few hundredths of a Dice point on the means.
2. **One training seed.** Every plug-in was trained once (seed 0); GPU training is not bit-reproducible, so a level 3
   run gives different plug-ins. The paper's intervals cover the sampling of test images only, not training
   variation; individual datasets can move by more than the means.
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
