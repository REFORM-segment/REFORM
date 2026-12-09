# Method

REFORM reads a frozen medical VLM and adds three parts: a trained **plug-in** that turns the VLM's features of
one image patch into dense evidence, a **segmentator** that encodes many patches and fuses their evidence, and a
label-free **decision layer**. The final model averages four such models built on four VLMs.

## Access model

From the frozen VLM, REFORM reads the patch tokens after blocks 4, 8 and 12 of the image tower and, from the
text tower, the token states and the projected sentence embedding (`reform/encoders.py`). No weight is changed
and no gradient enters the VLM: the encoder's parameters have `requires_grad=False`, the module is locked in eval
mode, and `reform/train.py` checks a sha256 fingerprint of all its parameters before and after every training
run (recorded as `encoder_frozen_verified` in each `train_meta.json`).

## Pipeline for one image and its sentence T0

1. **Text.** The sentence is parsed into wording-independent clues (location zones, count, size, colour,
   shape, margin, finding, normal) and re-rendered in the source dataset's style (T1). Per test image, T1 is used
   only if the VLM's own text encoder finds it closer to the source training sentences than T0
   (`reform/text.py`, `reform/predict.py`).
2. **Patches.** A deterministic superset of patches covers the image: grids 1x1 to 4x4, random multi-scale
   squares, boxes around SLIC superpixels and around two levels of merged superpixel regions; a per-modality
   *patch policy* selects a subset (`reform/patches.py`, `reform/policy.py`).
3. **Plug-in.** Each patch is cut from the original pixels, resized to the encoder input (352 px), encoded by the
   frozen VLM and decoded by the plug-in into a probability map P_j and a predicted squared-error map E_j
   (`reform/plugin.py`).
4. **Fusion.** The patch maps are fused into one relevance map by weighted, edge-aware inverse reconstruction
   (`reform/fusion.py`).
5. **Ensemble.** The relevance maps and presence probabilities of the four VLMs' models are averaged
   (`reform/ensemble.py`).
6. **Decision.** Presence gate, calibration, location prior, per-image expected-Dice threshold and count rule
   give the mask (`reform/decision.py`).

## Equations and their code

| paper | quantity | code |
|---|---|---|
| Eq. 1 (weights) | w_j(p) = pi_j · t_j(p) · r_j(p) / mean_w with pi_j = f_j^gamma (× whole-image weight × size-word factor × exp(table cell)), r_j = 1/(1 + E_j/tau) or 1 | `fusion.prior_weights`, `fusion._obs` (taper t_j), `fusion.dense_terms` (r_j, tau, mean_w) |
| Eq. 2 (inverse problem) | h* = argmin Σ_j Σ_p w_j(p)(h_p − P_j(p))² + λ_g hᵀL h + λ_sp Σ_s Σ_{p∈s}(h_p − mean_s h)² + η‖h‖² | normal equations and Jacobi-preconditioned CG in `fusion._solve_batch` / `fusion.solve_settings`; L from `Segmentator.image_edge_weights` |
| App. A (plug-in) | lateral 1×1 projections of blocks 4/8/12, fusion blocks (self-attention, image→text and text→image cross-attention, MLP), FiLM, decoder, pixel stem, text spatial prior, presence and reliability heads | `plugin.PlugIn`, `plugin.FusionBlock` |
| App. A (loss) | BCE + soft Dice on main and auxiliary outputs, presence BCE, reliability BCE against the detached squared error | `train.seg_loss`, `train.train_plugin` |
| App. B (metric) | per-image Dice with MedCLIPSeg's rules for empty masks | `decision.medclipseg_dsc` |
| Sec. 3.4 (decision) | calibration sigmoid(a·logit(H)+b); location prior H(1 − α + αZ); expected-Dice cut maximising 2Σ_{i≤k}q_i/(k + Σ_i q_i); count rule | `decision.calibrate`, `decision.zone_map`, `decision.ed_cut`, `decision.keep_components`, `decision.make_mask` |

## Constants (all in `configs/reform.yaml`)

Fusion grid g = 192; σ_g = 0.1 on colours in [0, 1]; λ_sp = 0.2 with 200 SLIC superpixels; η = 1e-3; border taper
over the outer 8 % of interior patch sides, floor 0.05; CG from the weighted average of the votes, at most 300
iterations, relative residual 1e-5. λ_g, γ, the whole-image weight, the size-word factor, the reliability type and
the log-weight table are part of each patch policy.

## Modality-specific versus shared

Specific to each source dataset (modality): plug-in weights, training length, augmentation family, the chosen
checkpoint, the patch policy, the source-style rewriting, calibration and location strength. Shared: the plug-in
architecture (fusion depth per VLM), the optimisation recipe, the fusion constants above and the decision rules.
At test time a dataset is routed to the plug-ins of its modality, as the benchmark prescribes.

## What the method uses from the sentences

The benchmark gives one sentence per test image; for colonoscopy and breast ultrasound these sentences state
count, size and location words that the benchmark authors computed from the reference masks. The presence gate,
the location prior and the count rule read these words. `docs/results.md` reports the ensemble with and without
these rules (79.74 / 82.33 with, 78.93 / 81.66 without).
