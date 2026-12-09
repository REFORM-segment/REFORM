# Reference files

Small result files of the published method, used by `scripts/paper_tables.py`, `scripts/paper_figures.py`,
`scripts/data_tables.py` and the tests. Licence of the
per-image result files: CC-BY-NC-4.0 (`LICENSE-ARTIFACTS.md`).

| file | content |
|---|---|
| `results/<model>/per_image_dsc.csv.gz` | per-image Dice (`dataset, variant, stem, dsc`; variants `none`, `cal`, `full`, `picked_T1`) of the ensemble, the four plug-ins and the reliability ablation |
| `results/<model>/decisions.json` | decision-layer choices on source validation data |
| `policies/<member>/<source>.json` | the 16 patch policies (chosen policy, all candidates, scores, accuracy-versus-patches curve) |
| `size_priors.json` | mask-area quantiles per size word and source (training masks) |
| `published_table2.csv` | the eleven methods of MedCLIPSeg's Table 2 |
| `published_medclipseg_table5.json` | MedCLIPSeg's backbone ablation (its Table 5), for the same-VLM comparison |
| `medclipseg_rerun/per_image_dsc.csv` | MedCLIPSeg's per-image Dice from the re-run (`scripts/medclipseg_rerun/`) |
| `duplicate_pairs.csv` | duplicate images found by `scripts/find_duplicates.py` |
| `expected_numbers.json` | the numbers printed in the paper: `values` for `paper_tables.py --check`, `data_values` for `data_tables.py --check`, and the values that are not regenerated with the reason (`not_reproduced`, `data_not_reproduced`) |
| `cache_sha256.json` | content digests of the patch cache built on the hosts of the original runs |
| `artifacts_sha256.txt` | checksums of the released files |
| `archive/development_results.csv` | means of every configuration evaluated during development (ablation table, development figure) |
| `archive/per_image/` | per-image Dice of development configurations: ablations, larger plug-ins, native input size (members and ensemble), per-modality constants, the primary ensemble |
| `archive/policy_searches.json` | the 28 patch-policy searches of the development |
| `archive/training_runs/` | all 88 plug-in training runs: one row per run (`runs.csv`: configuration, parameters, minutes, best epoch) and per epoch (`epochs.csv.gz`: loss, validation proxy Dice) |
| `archive/validation_choices.json` | source-validation scores behind the choice of input size, fusion depth and (not kept) per-modality constants |
