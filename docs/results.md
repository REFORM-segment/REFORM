# Results

Run `python scripts/paper_tables.py --check` to regenerate the aggregate results from the committed
[reference files](../reference/) and check the recorded manuscript values. It writes `paper_numbers.json`
and `paper_tables.md`. See the [evaluation guide](evaluation-and-statistics.md) for the statistical methods.

## Dice (%) of the final models on the 14 test sets

BUSI, Kvasir, BTMRI and ISIC are source-dataset test splits. The other ten datasets are targets. Each
test set contributes equally to the 10-target and 14-set means.

| model | BUSI | BUSBRA | BUSUC | BUID | UDIAT | Kvasir | ColonDB | ClinicDB | CVC300 | BKAI | BTMRI | BRISC | ISIC | UWaterloo | mean 10 | mean 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BiomedCLIP | 81.03 | 69.26 | 76.27 | 71.42 | 72.57 | 87.47 | 64.85 | 74.80 | 84.39 | 78.79 | 88.03 | 82.41 | 92.28 | 80.93 | 75.57 | 78.89 |
| Open-PMC-CLIP | 81.75 | 76.78 | 83.70 | 78.33 | 74.68 | 88.27 | 68.92 | 80.78 | 84.97 | 73.48 | 89.32 | 83.82 | 91.90 | 80.25 | 78.57 | 81.21 |
| UniMed-CLIP | 80.70 | 71.80 | 78.39 | 71.06 | 73.65 | 87.66 | 64.96 | 77.89 | 80.91 | 75.57 | 88.89 | 83.73 | 91.80 | 72.49 | 75.04 | 78.54 |
| PubMedCLIP | 80.97 | 57.39 | 69.38 | 66.88 | 67.38 | 85.45 | 64.22 | 77.81 | 85.66 | 81.19 | 86.33 | 78.55 | 92.21 | 74.80 | 72.33 | 76.30 |
| **REFORM (ensemble)** | 83.30 | 78.25 | 81.52 | 75.07 | 77.32 | 89.75 | 71.21 | 82.21 | 88.85 | 80.54 | 89.83 | 84.35 | 92.37 | 78.05 | 79.74 | 82.33 |

95 % intervals: REFORM mean 10 [78.09, 81.3], mean 14 [81.0, 83.58]; single plug-ins (mean 14):
BiomedCLIP [77.51, 80.23]; Open-PMC-CLIP [79.91, 82.48]; UniMed-CLIP [77.03, 79.94]; PubMedCLIP [74.93, 77.64].

Taking, for each test set, the best of the four plug-ins (an oracle reference, chosen with test results) gives
79.48 / 81.88.

## Against the published methods (MedCLIPSeg, Table 2)

REFORM has the highest point estimates on both means and on seven test sets (BUSBRA, UDIAT, CVC-ClinicDB,
CVC-300, BKAI, BTMRI and BRISC). MedCLIPSeg's published means are 79.02 and 81.90. On the seven sets where
it leads, REFORM trails by 0.17 Dice points on ISIC to 5.48 points on UWaterloo.

In [MedCLIPSeg’s published backbone ablation](../reference/published_medclipseg_table5.json), its model
scores higher than the single REFORM plug-in on all three shared backbones. The target mean differs by
3.98 Dice points for UniMed-CLIP, 1.51 for BiomedCLIP and 0.72 for PubMedCLIP. These are comparisons
of published means. The paired image-level analysis below compares the four-member REFORM ensemble
with MedCLIPSeg on UniMed-CLIP.

## Paired comparison with the MedCLIPSeg re-run (same 3,648 images)

| Test sets | REFORM minus MedCLIPSeg (Dice points) | 90% CI | 95% CI | 90% lower bound above −2 |
|---|---|---|---|---|
| 10 targets | +0.73 | [−0.38, +1.97] | [−0.61, +2.24] | Yes |
| All 14 sets | +0.44 | [−0.39, +1.33] | [−0.52, +1.51] | Yes |
| 9 targets, excluding CVC-300 | −0.08 | [−1.26, +1.22] | [−1.53, +1.48] | Yes |
| 10 targets, excluding exact and near copies of source training or validation images | +0.74 | [−0.40, +1.90] | [−0.64, +2.14] | Yes |

The means clear the post hoc −2-point margin, and every interval includes zero. The re-run is within
0.07 Dice points of the published value on every test set. After Holm correction across the 14 sets,
both paired tests find higher Dice for REFORM on BUSBRA, CVC-300, BTMRI and BRISC, and higher Dice for
MedCLIPSeg on BUSUC. REFORM has higher Dice on 1,852 images, lower Dice on 1,197, and equal Dice on 599.

The [Kvasir-SEG example from Figure 3](assets/figures/qualitative/06-kvasir-seg.webp) is the largest-gain case from that source-test split
(0.7134 vs 0.5063 Dice). Across the entire 100-image Kvasir-SEG test split, the corresponding averages
are 89.75% for REFORM and 90.14% for the MedCLIPSeg re-run. See the [figure provenance](assets/figures/README.md)
and the committed [REFORM](../reference/results/ensemble/per_image_dsc.csv.gz) and
[MedCLIPSeg scores](../reference/medclipseg_rerun/per_image_dsc.csv).

## Effect of fusion, reliability and text rules

| Matched comparison | Change in mean Dice across 10 targets |
|---|---:|
| Multi-patch reconstruction versus a whole-image view | +2.65 to +5.73 points across four two-block development plug-ins |
| Learned versus uniform reliability with Open-PMC-CLIP, using the same patches | +0.46 points (95% CI [+0.10, +0.82]) |
| Final ensemble versus its strongest single member (Open-PMC-CLIP) | +1.17 points (95% CI [+0.34, +2.04]) |

With the count and location rules disabled and calibration retained, the ensemble scores 78.93 across
the 10 targets and 81.66 across all 14 sets. The rules add +0.81 and +0.67 Dice points respectively
(95% paired intervals [+0.53, +1.08] and [+0.46, +0.89]). In both variants the models still use the
supplied captions, which include mask-derived information for breast ultrasound and colonoscopy.
See the [full ablation table](ablations.md) and [Figure 8](index.html#benchmark-analysis).
