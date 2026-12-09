# Reference files

Small result files of the published method, used by `scripts/paper_tables.py` and the tests. Licence of the
per-image result files: CC-BY-NC-4.0 (`LICENSE-ARTIFACTS.md`).

| file | content |
|---|---|
| `results/<model>/per_image_dsc.csv.gz` | per-image Dice (`dataset, variant, stem, dsc`; variants `none`, `cal`, `full`, `picked_T1`) of the ensemble, the four plug-ins and the reliability ablation |
| `results/<model>/decisions.json` | decision-layer choices on source validation data |
| `policies/<member>/<source>.json` | the 16 patch policies (chosen policy, all candidates, scores, accuracy-versus-patches curve) |
| `size_priors.json` | mask-area quantiles per size word and source (training masks) |
| `published_table2.csv` | the eleven methods of MedCLIPSeg's Table 2 |
| `medclipseg_rerun/per_image_dsc.csv` | MedCLIPSeg's per-image Dice from the re-run (`scripts/medclipseg_rerun/`) |
| `duplicate_pairs.csv` | duplicate images found by `scripts/find_duplicates.py` |
| `expected_numbers.json` | the numbers printed in the paper, for `paper_tables.py --check` |
| `cache_sha256.json` | content digests of the patch cache built on the hosts of the original runs |
| `artifacts_sha256.txt` | checksums of the released files |
| `archive/` | results of configurations measured during development, used by the ablation table (`docs/ablations.md`) |
