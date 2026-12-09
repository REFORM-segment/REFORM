# Segmentator: patches, fusion, patch policies and prediction

## Patch superset and cache

For every image, `patches.superset_patches` builds the superset of all patches any policy can use: grids 1x1 to
4x4 (tiles enlarged by 25 %), the first 64 random squares (side 0.4-0.75 of the short image side, log-uniform,
seeded by a hash of the image id), boxes around both levels of merged superpixel regions (24 and 6 regions,
box x1.3, minimum side 0.3) and up to 64 boxes around SLIC superpixels (200 segments on a copy with long side
256, box x1.5). The superset is model-independent, so it is computed once:

```bash
reform cache --out runs/patch_cache                 # all 14 datasets, validation and test splits
reform cache --out runs/patch_cache --check         # content sha256 per file (compare with reference/cache_sha256.json)
```

## Fusion

See `method.md` for the objective. `fusion.prepare_dense` places each patch's sampled evidence on the 192 x 192
grid; `fusion.dense_terms` builds the data term for any number of prior-weight rows; `fusion.fuse_dense` solves
all rows in one batched conjugate-gradient loop with per-row stopping. The solution is clamped to [0, 1] and
resized to the image (bilinear).

## Patch policy (per VLM and source)

```bash
reform learn-policy --member unimed_clip --source BTMRI --checkpoints runs/checkpoints --cache runs/patch_cache
```

On up to 150 source-validation images (FIT = even, CHECK = odd positions, after a seeded subsample):

1. budget: all 180 combinations of grid size (2, 3, 4), random squares (4-64), hierarchical levels (none, L2,
   L1+L2) and superpixel boxes (0-64) with the reference weighting, scored on FIT;
2. weighting on that budget: γ ∈ {−2, −1, 0, 1, 2}, size-word factor on/off, λ_g ∈ {0.5, 1, 2, 4}, whole-image
   weight ∈ {0.5, 1, 2}, reliability uniform/learned, scored on FIT;
3. a log-weight table over 4 patch types x 5 scale bins by random search (6 rounds of 40), scored on FIT;
4. the final choice on CHECK among the default policy, the step-1, step-2 and step-3 results (ties to the simpler).

Scores are the mean Dice of the per-image expected-Dice mask with the presence gate. For brain MRI, BiomedCLIP and
UniMed-CLIP searched only budgets with 48-96 patches on average and without the default
(`policy_constraints` in `configs/members.yaml`). The 16 policies of the final ensemble are in
`reference/policies/<member>/<source>.json` (all candidates, scores and the accuracy-versus-patches curve).

## Prediction

```bash
reform predict --member open_pmc_clip --source BUSI --checkpoints artifacts/checkpoints --cache runs/patch_cache
```

For the source validation set (sentence T0) and every test set of the source's modality (per-image choice of T0 or
T1), the policy's patches are encoded once by the frozen VLM, decoded by the plug-in and fused. Output per variant
(`learned`; `uniform_rel` = the same with uniform reliability), dataset and split: `prob/<stem>.png` (uint8 map
at the original resolution) and `predictions.csv` (presence, sentence used, similarities, number of patches). No
reference mask is read.

Options for variants: `--head last` (needs a policy learned for `last`), `--sigma-g`, `--lambda-sp`,
`--sp-segments` (fusion constants; see `ablations.md`).
