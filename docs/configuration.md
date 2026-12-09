# Configuration reference

All settings live in YAML files; nothing method-relevant is hard-coded. Override files (`--override`) are
deep-merged into `configs/reform.yaml` in order; a `null` value switches a feature off.

## `configs/reform.yaml`

| key | value | meaning |
|---|---|---|
| `vlms` | `configs/vlms.yaml` | pinned VLM table |
| `encoder.size` | 352 | encoder input size of every patch (position embeddings resampled) |
| `encoder.taps` | [3, 7, 11] | image-tower blocks read (0-based; blocks 4, 8, 12) |
| `model.d` | 256 | plug-in width |
| `model.n_fuse` | 2 | fusion blocks (overridden per member by `members.yaml`) |
| `model.heads` | 8 | attention heads |
| `model.prior_res` | 16 | resolution of the text spatial prior |
| `model.dec_ch` | [128, 64, 32, 32] | decoder channels per 2x upsampling |
| `model.stem_ch` | 32 | pixel-stem channels |
| `model.rel_head` | true | reliability (predicted-error) head |
| `train.epochs` | Kvasir 50, BUSI 60, ISIC 40, BTMRI 20 | epochs per source |
| `train.batch`, `lr`, `weight_decay`, `warmup_steps`, `schedule`, `grad_clip`, `amp` | 16, 2e-4, 0.05, 200, cosine, 1.0, float16 | optimisation |
| `train.workers`, `preload_max_side` | 7, 1024 | data loading (images cached in RAM, long side ≤ 1024) |
| `train.seed` | 0 | seed of everything random in training |
| `train.aug.min_area`, `p_full` | 0.2, 0.3 | random patch area range lower bound; probability of the whole image |
| `train.text.p_original` | 0.5 | probability of keeping the sentence when clue dropout is not applied |
| `train.text.n_variants`, `p_word_drop` | 6, 0.15 | word-dropout paraphrases |
| `train.text.p_text_drop` | 0.1 | probability of removing the text contribution |
| `train.text.clue_dropout` | p 0.3; drop location 0.15, finding 0.3, other 0.5; style per source | clue dropout (null = off) |
| `train.loss` | aux 0.4, presence 0.2, reliability 1.0 | loss weights |
| `train.checkpoint`, `val_every` | [best, last], 2 | checkpoints and validation frequency |
| `train.modality` | per source | augmentation family |
| `train.dg_aug` | per modality: transform → probability and ranges | modality-specific augmentation (null = off) |
| `text_style` | per source | style of the source-style rewrite T1 |
| `segmentator.size` | 352 | must equal `encoder.size` |
| `segmentator.grid` | 192 | fusion grid |
| `segmentator.seed` | 0 | seed of the random patches (hashed with each image id) |
| `segmentator.patch_selection` | grids, random squares, SLIC (200 segments), hierarchical levels (24, 6) | patch generators |
| `segmentator.border_taper`, `sigma_g`, `lambda_sp`, `sp_levels`, `eta` | 0.08, 0.1, 0.2, [superpixel], 1e-3 | fusion constants |
| `segmentator.cg_iters`, `cg_rtol` | 300, 1e-5 | conjugate gradients |
| `segmentator.batch` | 16 | patches per encoder batch |
| `policy.max_images`, `seed` | 150, 0 | validation subsample for the policy search |
| `policy.superset` | grid ≤ 4, random ≤ 64, superpixel ≤ 64 | patch superset |
| `policy.default` | grid 2, random 4, L2, superpixel 0; uniform, λ_g 0.5, γ 2 | the fixed default policy |
| `policy.budgets` | grid, random, hier, superpixel lists | the 180 budgets |
| `policy.reference` | learned, λ_g 1, γ 2, whole-image 1 | weighting used to score budgets |
| `policy.weighting` | lists | the weighting grid |
| `policy.size_weight` | k 2, σ 0.5, min fraction 0.15, min n 10 | size-word factor |
| `policy.table` | 6 rounds x 40 candidates, σ 0.5, decay 0.7 | log-weight table search |
| `decision.calibration_pixels_per_image` | 4096 | pixels per image for Platt calibration |
| `decision.location_sigma`, `location_alpha_grid` | 0.25, [0, 0.25, 0.5, 0.75] | location prior |
| `decision.size_min_n` | 10 | minimum training masks for a size-word prior |
| `decision.presence_cut` | 0.5 | presence gate |
| `decision.seed` | 0 | pixel sampling for calibration |

## Other files

* `configs/members.yaml`: the ensemble members (VLM, fusion depth, patch-policy constraints).
* `configs/vlms.yaml`: VLM repositories, revisions, sha256, licences; BiomedBERT revision.
* `configs/data.yaml`: dataset revision, zip sha256, test-image counts.
* `configs/artifacts.yaml`: where the released files are hosted.
* `configs/ablations/*.yaml`: overrides for the re-runnable ablations (`ablations.md`).
