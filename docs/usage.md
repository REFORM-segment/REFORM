# Command-line reference

`reform <command> --help` prints all options. Paths default to `runs/…` and `reference/…` relative to the
repository root. All commands load model files offline (`HF_HUB_OFFLINE=1`); set `REFORM_ONLINE=1` to allow
downloads. The data root is `REFORM_DATA_ROOT`.

| command | inputs | outputs |
|---|---|---|
| `reform size-priors --out reference/size_priors.json` | source training masks and sentences | area quantiles per size word and source |
| `reform train --member M --source S --out runs/checkpoints` | data, VLM | `runs/checkpoints/M/S/{best.pt,last.pt,train_meta.json,train_log.jsonl}` |
| `reform cache --out runs/patch_cache [--datasets …] [--check]` | images | `runs/patch_cache/<dataset>_<split>.pkl` |
| `reform learn-policy --member M --source S [--heads best last]` | checkpoints, cache, source validation masks | `runs/policies/M/S.json` |
| `reform predict --member M --source S [--policies reference/policies] [--variants learned uniform_rel]` | checkpoints, cache, policy | `runs/predictions/M/S/<variant>/<dataset>_<split>/{prob/*.png,predictions.csv}`, `policy_used.json` |
| `reform ensemble --predictions runs/predictions --out runs/predictions/ensemble [--weights file]` | members' maps | the ensemble in the same layout, `members.json` |
| `reform evaluate --model DIR --out DIR [--folder uniform_rel]` | a model's maps, reference masks | `decisions.json`, `per_image_dsc.csv.gz`, `table.csv`, `table.md` |

Common options: `--config`, `--override` (ablation files), `--members`, `--name` (output name of a variant),
`--device` (`auto`, `cuda`, `cpu`), `--limit N` (first N images; smoke tests).

Scripts:

| script | purpose |
|---|---|
| `scripts/download_data.py`, `download_vlms.py`, `download_artifacts.py` | pinned, checksum-verified downloads |
| `scripts/reproduce.py {eval,infer,full}` | the reproduction levels (`reproducibility.md`) |
| `scripts/paper_tables.py [--results DIR] --check` | all tables and statistics of the paper, checked |
| `scripts/paper_figures.py` | the paper's data figures (needs `requirements/figures.txt`) |
| `scripts/qualitative_panel.py --predictions DIR --medclipseg-outputs DIR` | the paper's qualitative figure (data, released maps, MedCLIPSeg re-run) |
| `scripts/data_tables.py --check` | the data appendix: dataset sizes, empty masks, image sizes, clue shares (needs the data) |
| `scripts/rankdice_check.py --predictions DIR` | the expected-Dice cut against exact RankDice on source-validation maps |
| `scripts/find_duplicates.py` | duplicate images of the benchmark |
| `scripts/medclipseg_rerun/run.sh` | MedCLIPSeg re-run for the paired comparison |
