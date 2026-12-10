# Command-line reference

`reform <command> --help` prints all options. The same entry point is available as
`python -m reform.cli`. Run from the repository root to use the default paths. The data
root is `REFORM_DATA_ROOT` or `data/medclipseg` when the variable is unset.

Commands that load VLMs default to the pinned Hugging Face cache in offline mode. Populate
it with `python scripts/download_vlms.py` before training or prediction. To permit online
model loading, set `REFORM_ONLINE=1` and unset `HF_HUB_OFFLINE` or set it to `0` if your
environment already defines it.

| command | inputs | outputs |
|---|---|---|
| `reform size-priors --out runs/size_priors.json` | source training masks and sentences | area quantiles per size word and source |
| `reform train --member M --source S --out runs/checkpoints` | data, VLM | `runs/checkpoints/M/S/{best.pt,last.pt,train_meta.json,train_log.jsonl}` |
| `reform cache --out runs/patch_cache [--datasets …] [--check]` | images | `runs/patch_cache/<dataset>_<split>.pkl` |
| `reform learn-policy --member M --source S [--heads best last]` | checkpoints, cache, source validation masks | `runs/policies/M/S.json` |
| `reform predict --member M --source S [--policies reference/policies] [--variants learned uniform_rel]` | VLM, checkpoints, cache, patch policy, prediction images and sentences, source training sentences | `runs/predictions/M/S/<variant>/<dataset>_<split>/{prob/*.png,predictions.csv}`, `policy_used.json` |
| `reform ensemble --predictions runs/predictions --out runs/predictions/ensemble [--weights file]` | members' maps | the ensemble in the same layout, `members.json` |
| `reform evaluate --model DIR --out DIR [--folder uniform_rel]` | a model's maps, reference masks | `decisions.json`, `per_image_dsc.csv.gz`, `table.csv`, `table.md` |

The PNGs from `reform predict` store fused probabilities. The evaluator builds binary
masks in memory to compute Dice. The [qualitative figure script](../scripts/qualitative_panel.py)
shows how to call `make_mask` with a map and the fitted decision parameters.

Common options: `--config`, `--override` (ablation files), `--members`, `--name` (output name of a variant),
`--device` (`auto`, `cuda`, `cpu`), `--limit N` (first N images; smoke tests).

Scripts:

| script | purpose |
|---|---|
| `scripts/download_data.py`, `download_vlms.py`, `download_artifacts.py` | downloads verified against committed checksums |
| `scripts/reproduce.py {eval,infer,full}` | [reproduction levels](reproducibility.md) |
| `scripts/paper_tables.py [--results DIR] --check` | 474 manuscript results and statistics checked against the committed reference values |
| `scripts/paper_figures.py` | the paper's data figures (needs `requirements/figures.txt`) |
| `scripts/qualitative_panel.py --predictions DIR --medclipseg-outputs DIR` | the paper's qualitative figure (data, released maps, MedCLIPSeg re-run) |
| `scripts/data_tables.py --check` | the data appendix: dataset sizes, empty masks, image sizes, clue shares (needs the data) |
| `scripts/rankdice_check.py --predictions DIR` | the expected-Dice cut against exact RankDice on source-validation maps |
| `scripts/find_duplicates.py` | duplicate images of the benchmark |
| `scripts/medclipseg_rerun/run.sh` | MedCLIPSeg re-run for the paired comparison |
