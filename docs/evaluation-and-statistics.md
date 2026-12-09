# Evaluation and statistics

## Metric

Per image, MedCLIPSeg's Dice (`utils/eval.py`, commit 31d2220), re-implemented in `decision.medclipseg_dsc`:
the predicted mask is resized to the reference size by nearest neighbour; both empty → 1; reference empty and
prediction non-empty → 0; otherwise 2|A ∩ B| / (|A| + |B|), rounded to 4 decimals. A dataset's score is the mean
over its images × 100; **mean 10** averages the 10 unseen target datasets, **mean 14** all 14 test sets (unweighted).

## Evaluation of one model

```bash
reform evaluate --model runs/predictions/ensemble --out runs/evaluation/ensemble
```

Writes `decisions.json`, `per_image_dsc.csv.gz` (columns `dataset, variant, stem, dsc`; variants `none`, `cal`,
`full`, and `picked_T1` for single models) and `table.csv` / `table.md`. Row `full` is the model's result.

## Statistics (`reform/stats.py`, used by `scripts/paper_tables.py`)

* **95 % intervals of a model's means**: 2,000 bootstrap draws (seed 0) resampling images with replacement within
  each dataset (`bootstrap_ci`).
* **Ablations**: paired bootstrap of the per-image differences between two configurations on the same images
  (`paired_rows`).
* **Comparison with MedCLIPSeg**: MedCLIPSeg's per-image Dice from our re-run of its official code and checkpoints
  (`scripts/medclipseg_rerun/`; within 0.07 points of its published means on every set). The same bootstrap draw is
  applied to both methods (`paired_vs`). REFORM is called non-inferior if the 90 % interval of the paired difference
  in a mean lies above −2 Dice points (a one-sided test at α = 0.05); the margin was set after the results were known.
* **Per-dataset tests**: two-sided bootstrap p-values and paired sign-flip permutation p-values (100,000 flips), each
  with Holm correction over the 14 test sets (`holm`, `signflip_p`).
* **Sensitivity**: without CVC-300 (9 targets / 13 sets) and without test images that copy source training or
  validation images (`reference/duplicate_pairs.csv`).
* **Datasets as the resampling unit** (`dataset_bootstrap`): two-stage bootstrap of the mean per-dataset difference
  on the ten targets; each of 10,000 draws (seed 0) resamples the datasets and then the images within each drawn
  dataset. It gives [−1.98, +3.50], the paper's [−2.0, +3.5]; the bounds move by about 0.05 between seeds.
  `dataset_level` adds a t interval of the mean per-dataset difference ([−2.15, +3.61]) and a random-effects
  estimate ([−2.02, +3.63], Hartung-Knapp).

All intervals cover the sampling of test images only; each method was trained with one seed.
