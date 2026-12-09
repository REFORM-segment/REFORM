# Results

Every number on this page is produced by `python scripts/paper_tables.py --check` from the files in `reference/`
(output `paper_numbers.json`, `paper_tables.md`) and checked against the paper (`reference/expected_numbers.json`).

## Dice (%) of the final models on the 14 test sets

Sources: BUSI, Kvasir, BTMRI, ISIC; the others are unseen targets.

| model | BUSI | BUSBRA | BUSUC | BUID | UDIAT | Kvasir | ColonDB | ClinicDB | CVC300 | BKAI | BTMRI | BRISC | ISIC | UWaterloo | mean 10 | mean 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BiomedCLIP | 81.03 | 69.26 | 76.27 | 71.42 | 72.57 | 87.47 | 64.85 | 74.80 | 84.39 | 78.79 | 88.03 | 82.41 | 92.28 | 80.93 | 75.57 | 78.89 |
| Open-PMC-CLIP | 81.75 | 76.78 | 83.70 | 78.33 | 74.68 | 88.27 | 68.92 | 80.78 | 84.97 | 73.48 | 89.32 | 83.82 | 91.90 | 80.25 | 78.57 | 81.21 |
| UniMed-CLIP | 80.70 | 71.80 | 78.39 | 71.06 | 73.65 | 87.66 | 64.96 | 77.89 | 80.91 | 75.57 | 88.89 | 83.73 | 91.80 | 72.49 | 75.04 | 78.54 |
| PubMedCLIP | 80.97 | 57.39 | 69.38 | 66.88 | 67.38 | 85.45 | 64.22 | 77.81 | 85.66 | 81.19 | 86.33 | 78.55 | 92.21 | 74.80 | 72.33 | 76.30 |
| **REFORM (ensemble)** | 83.30 | 78.25 | 81.52 | 75.07 | 77.32 | 89.75 | 71.21 | 82.21 | 88.85 | 80.54 | 89.83 | 84.35 | 92.37 | 78.05 | 79.74 | 82.33 |

95 % intervals: REFORM mean 10 [78.09, 81.3], mean 14 [81.0, 83.58]; single plug-ins (mean 14):
BiomedCLIP [77.51, 80.23]; Open-PMC-CLIP [79.91, 82.48]; UniMed-CLIP [77.03, 79.94]; PubMedCLIP [74.93, 77.64].

Without the count and location rules (calibration kept) the ensemble scores 78.93 / 81.66.
Taking, for each test set, the best of the four plug-ins (an oracle reference, chosen with test results) gives
79.48 / 81.88.

## Against the published methods (MedCLIPSeg, Table 2)

REFORM ranks first of the twelve methods on both means and is best on 7 test sets
(BUSBRA, UDIAT, ClinicDB, CVC300, BKAI, BTMRI, BRISC). MedCLIPSeg (published: 79.02 / 81.90)
is best on the others; REFORM minus MedCLIPSeg there: BUSI -2.42, BUSUC -2.85, BUID -3.92, Kvasir -0.40, ColonDB -0.69, ISIC -0.17, UWaterlooSkinCancer -5.48.

## Paired comparison with the MedCLIPSeg re-run (same 3,648 images)

| | difference | 90 % CI | 95 % CI | non-inferior at −2 |
|---|---|---|---|---|
| mean 10 | +0.73 | [-0.38, 1.97] | [-0.61, 2.24] | True |
| mean 14 | +0.44 | [-0.39, 1.33] | [-0.52, 1.51] | True |
| mean 9 (without CVC-300) | -0.08 | [-1.26, 1.22] | [-1.53, 1.48] | True |
| mean 10 without copies of source training/validation images | +0.74 | [-0.4, 1.9] | [-0.64, 2.14] | True |

After Holm correction over the 14 test sets (bootstrap and sign-flip p-values agree), REFORM is better on
BUSBRA, CVC300, BTMRI, BRISC and MedCLIPSeg on BUSUC.
REFORM is better on 1,852 and worse on 1,197 of the 3,648 test images.
The MedCLIPSeg re-run is within 0.07 points of its published value on every test set.

## Ablations

See `ablations.md`.
