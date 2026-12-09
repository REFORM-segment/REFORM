# Ablations: what worked and what did not

`scripts/paper_tables.py` regenerates every row of the paper's ablation table (key `ablation` of its output) from
the files in `reference/` and checks it against the paper. The method was developed in stages; some rows compare
configurations of an earlier stage, whose results are archived:

* `reference/archive/development_results.csv`: Dice per test set and the two means of every evaluated configuration
  (rows identified by `id`); the matched comparisons below take differences of these rows;
* `reference/archive/per_image/*.csv.gz`: per-image Dice of the later configurations, for paired intervals;
* `reference/archive/policy_searches.json`: the 28 patch-policy searches (3 VLMs x 4 sources + PubMedCLIP x 2 sources,
  each for the best and the last checkpoint).

"Re-runnable" means the configuration can be re-run with this code (command below); "archived" means it belongs to an
earlier stage of development and is documented by its archived results only.

| row (paper) | value (mean 10) | definition | status |
|---|---|---|---|
| Multi-patch inverse reconstruction | +2.65 to +5.73 | learned fusion vs one whole-image view; same plug-in, best checkpoint, sentence T0, no calibration or rules, per-image cut; 4 VLMs (rows 32-38, 66-72, 100-106, 134-140) | archived |
| Modality-specific augmentation | +2.52 [+1.43, +3.62] | Open-PMC-CLIP final vs retrained without it; paired | re-runnable: `--override configs/ablations/no_dg_aug.yaml` for train, learn-policy, predict |
| Ensemble of four VLMs | +1.17 [+0.34, +2.04] | final ensemble vs Open-PMC-CLIP (best single); paired | re-runnable (the final pipeline) |
| Per-image prompt choice | +0.26 to +2.19 | per-image choice vs sentence T0, full pipeline; 3 VLMs (rows 169/175, 187/193, 205/211) | archived |
| Count and location rules | +0.78 to +1.02 | full vs calibration only; 3 VLMs (rows 169/168, 187/186, 205/204) | archived; for the final models: rows `full` vs `cal` of `reform evaluate` |
| Patch policy per modality | +0.41 to +1.28 | learned policy vs the fixed default policy, full pipeline; 3 VLMs (rows 169/172, 187/190, 205/208) | archived |
| Best-validation checkpoint | +0.50 to +1.43 | best vs last checkpoint, full pipeline; 3 VLMs (rows 169/178, 187/196, 205/214) | archived; `last.pt` is released |
| Clue dropout | +0.54 [−0.13, +1.24] | Open-PMC-CLIP final vs retrained without it; paired | re-runnable: `--override configs/ablations/no_clue_dropout.yaml` |
| Learned reliability | +0.46 [+0.10, +0.82] | Open-PMC-CLIP with learned vs uniform reliability, same patches; paired | re-runnable: `reform predict --variants learned uniform_rel`, `reform evaluate --folder uniform_rel` |
| Per-image expected-Dice threshold | +0.57 to +1.87 (mean 14) | vs fixed 0.5, first development round, 3 VLMs (rows 15/13, 21/19, 27/25) | archived |
| Calibration | −0.06 to +0.70 | with vs without calibration; 4 VLMs, two development stages (rows 41/40, 75/74, 109/108, 143/142, 168/167, 186/185, 204/203, 234/235) | archived; final models: rows `cal` vs `none` |
| Learned per-image threshold | no gain | regressor correcting the expected-Dice cut, trained on source validation maps | archived (rows 36, 44, 70, 78, …) |
| Size rule; size-word weighting | size rule kept by UniMed-CLIP only; weighting chosen in 3 of 28 searches | decision layer and policy searches | archived counts; the size rule is part of `decision.val_decisions` |
| Rewritten prompt for every image | hurts UniMed-CLIP and PubMedCLIP | T1 vs T0 with learned fusion, no calibration or rules (rows 108/100, 142/134) | archived |
| Larger plug-ins | −1.47 to +1.40 | width 384, 12 heads, wider decoder vs final, per VLM; paired | re-runnable: `--override configs/ablations/larger_plugin.yaml` |
| Deeper fusion | ≤ 0.6 on validation | fusion depth 2/4/6 on source validation | archived (choice in `configs/members.yaml`) |
| Denser MRI budgets | ≤ 0.01 | 48-96 patches for brain MRI vs unconstrained (rows 230/205, 227/187) | re-runnable via `policy_constraints` |
| Encoders at native input size | −0.46 [−1.50, +0.45] | complete pipeline at 224 px (no resampled position embeddings) vs final ensemble; paired | re-runnable: `--override configs/ablations/native_input_size.yaml` everywhere |
| Per-modality constants and weights | −0.03 [−0.35, +0.29] | per-source σ_g, λ_sp, SLIC segments and ensemble weights chosen on validation vs final; paired | re-runnable with the values in `configs/ablations/per_modality_constants.yaml` |

## Re-running a training ablation (example: no modality-specific augmentation)

```bash
O=configs/ablations/no_dg_aug.yaml
for S in BUSI Kvasir ISIC BTMRI; do
  reform train        --member open_pmc_clip --name open_pmc_clip_no_dg_aug --source $S --override $O
  reform learn-policy --member open_pmc_clip --name open_pmc_clip_no_dg_aug --source $S --override $O --out runs/policies
  reform predict      --member open_pmc_clip --name open_pmc_clip_no_dg_aug --source $S --override $O --policies runs/policies
done
reform evaluate --model runs/predictions/open_pmc_clip_no_dg_aug --out runs/evaluation/open_pmc_clip_no_dg_aug
```

Compare its `per_image_dsc.csv.gz` with `reference/archive/per_image/open_pmc_clip_no_dg_aug.csv.gz` and with the
final plug-in using `reform.stats.paired_rows`. Results of a re-run are expected to differ from the archived ones
within the tolerances of `reproducibility.md`, because training is not bit-reproducible on GPUs.

## Per-modality constants

Predict each member with its source's constants and ensemble with the weights:

```bash
reform predict --member <m> --source Kvasir --sigma-g 0.05 --lambda-sp 1.0 --sp-segments 50 --out runs/predictions_permod
reform ensemble --predictions runs/predictions_permod --weights configs/ablations/per_modality_constants.yaml --out runs/predictions_permod/ensemble
```
