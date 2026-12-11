# REFORM figure sources

The manuscript-derived web plates come from the REFORM preprint by Tahir Miri, Arhun Abdullazade, Gautam Machiraju, Sanmi Koyejo and Christoph Lippert. The manuscript attributes its original artwork under CC BY 4.0. Third-party benchmark images retain their own terms.

| Figures | Source and web treatment |
| --- | --- |
| 1 | The [supplied workflow image](figure-01-workflow.png) contains the pipeline, symbol key and an expanded plug-in view. The homepage and repository README use the same 2,975 × 1,891 image. The website reproduces the Figure 1 caption from manuscript p. 4. |
| 2 | Manuscript p. 5. A schematic tile replaces the input-image inset. |
| 3 | Manuscript p. 10. The [complete plate](qualitative/figure-03-full.webp) preserves the paper’s arrangement and labels. The [carousel pairs](qualitative/manifest.json) place the original MedCLIPSeg and REFORM panels side by side at their native resolution with the manuscript’s contours. The manuscript’s Dice scores appear below each pair. The paper substitutes additional BUSBRA and ISIC cases for UDIAT, BUSUC and UWaterloo. |
| 4–7 | Manuscript pp. 25–28. The original validation curves, ablations, capacity and timing plots are cropped to their figure boundaries, with the axes and legends retained. |
| 8–9 | Manuscript pp. 34–35. The original benchmark comparison and development plots are cropped to their figure boundaries, with the axes and legends retained. |

The Kvasir-SEG source-test example uses image `cju30ajhw09sx0988qyahx9s8` from Kvasir-SEG, by Jha et al. (MMM 2020). Its per-image Dice is 0.5063 for the MedCLIPSeg re-run and 0.7134 for REFORM. The separate pair embedded in the repository README masks acquisition text. Refer to the [dataset publication](https://doi.org/10.1007/978-3-030-37734-2_37) and [Simula terms of use](https://datasets.simula.no/kvasir-seg/).

To regenerate the quantitative plots from the recorded data, use [`scripts/paper_figures.py`](../../../scripts/paper_figures.py) from the repository root. The [qualitative script](../../../scripts/qualitative_panel.py) reproduces the original selection and checks each displayed Dice score. The website’s [benchmark CSV](../benchmark.csv) combines test-set sizes from [`configs/data.yaml`](../../../configs/data.yaml), REFORM scores from [`reference/expected_numbers.json`](../../../reference/expected_numbers.json), and baseline scores from [`reference/published_table2.csv`](../../../reference/published_table2.csv). All CSV rows describe test sets, and the `split` column identifies the source or target role. Scores are in percent.
