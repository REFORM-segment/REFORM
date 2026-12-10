# Evaluation and statistics

## Metric

The evaluation follows MedCLIPSeg's per-image Dice (`utils/eval.py`, commit `31d2220`) in
[`decision.medclipseg_dsc`](../src/reform/decision.py). It resizes predictions to the reference size by
nearest neighbour, then computes $2|A \cap B|/(|A|+|B|)$ to four decimals. A matched empty prediction and
reference scores 1. A non-empty prediction on an empty reference scores 0. Empty references occur in BUSI,
BTMRI and BRISC and therefore contribute to their aggregate Dice.

A dataset's score is its mean per-image Dice × 100. **Mean 10** averages the ten targets, and **mean 14**
averages all test sets, giving equal weight to each included dataset.

## Evaluation of one model

```bash
reform evaluate --model runs/predictions/ensemble --out runs/evaluation/ensemble
```

The command writes `decisions.json`, `per_image_dsc.csv.gz` and `table.csv` / `table.md`. The `none` row
uses the presence gate and expected-Dice threshold. The `cal` row adds retained calibration. The `full`
row adds clue rules selected on source validation and is the reported result. The `picked_T1` row for
single models records whether each image used the rewritten prompt.

## Statistics (`reform/stats.py`, used by `scripts/paper_tables.py`)

- **95% intervals of a model’s means** use 2,000 percentile bootstrap draws (seed 0), resampling images
  with replacement within each dataset (`bootstrap_ci`). Ablations resample the per-image differences
  between configurations evaluated on the same images (`paired_rows`).
- **The MedCLIPSeg comparison** pairs each REFORM result with the score from the official code and
  checkpoint re-run, which is within 0.07 points of the published value on each set. Both methods share
  each draw (`paired_vs`). The post hoc non-inferiority analysis checks whether the lower bound of the 90%
  interval exceeds −2 Dice points, using a nominal one-sided α of 0.05. The observed intervals clear that
  threshold and include zero. See the
  [re-run instructions](../scripts/medclipseg_rerun/) and [paired results](results.md#paired-comparison-with-the-medclipseg-re-run-same-3648-images).
- **Per-dataset tests** use two-sided bootstrap p-values and paired sign-flip permutation p-values
  (100,000 flips), with Holm correction across the 14 test sets for each test (`holm`, `signflip_p`).
- **Duplicate sensitivity** either excludes all of CVC-300 or excludes test images flagged as exact or
  near copies of source training or validation images. The duplicate audit records 54 out of 60 CVC-300
  images as pixel-identical to CVC-ColonDB. See [duplicate pairs](../reference/duplicate_pairs.csv).
- **Dataset-level intervals** treat the benchmark datasets as the unit (`dataset_level`). The manuscript
  reports a 95% target-mean interval of [−2.0, +3.5] from an independent re-analysis. The repository’s
  95% intervals are [−2.15, +3.61] for the mean of dataset differences (t interval) and [−2.02, +3.63]
  for the random-effects estimate (Hartung–Knapp interval).

The image-bootstrap intervals reflect test-image sampling within the benchmark. Each method used one
training seed. The dataset-level intervals show how much additional uncertainty appears when the dataset
is the unit. The study reused the test sets during development, and the manuscript discloses which design
choices earlier test results informed. The paired findings apply to this benchmark under those conditions.
