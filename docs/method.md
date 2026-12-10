# Method

REFORM reads a frozen medical VLM and adds three parts: a trained **plug-in** that turns the VLM's features of
one image patch into dense evidence, a **segmentator** that encodes many patches and fuses their evidence, and a
label-free **decision layer**. The final model averages four such models built on four VLMs.

## Access model

From the frozen VLM, REFORM reads the patch tokens after blocks 4, 8 and 12 of the image tower and, from the
text tower, the token states and the projected sentence embedding ([encoder implementation](../src/reform/encoders.py)).
To support 352-pixel inputs, the loader resamples absolute position embeddings without learning. It then keeps
the loaded encoder in evaluation mode with `requires_grad=False`. The [training code](../src/reform/train.py)
checks a SHA-256 fingerprint before and after each run and records the result as `encoder_frozen_verified` in
`train_meta.json`. See the [encoder guide](models.md) for feature taps and provenance.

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
4. **Fusion.** The patch maps are fused into one relevance map by weighted, edge-aware inverse reconstruction.
   The selected policy either uses learned pixel-wise reliability or assigns uniform reliability to the votes
   ([fusion implementation](../src/reform/fusion.py)).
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

### Plug-in equations

For patch $j$, let $F_j^{(\ell)}$ be the frozen image tokens after encoder block $\ell$, $t$ the frozen text
token states, and $e$ the frozen sentence embedding. The plug-in projects these representations into its
working width using $1\times1$ convolutions for the visual tokens and linear maps for the language features.

$$
F_j = \operatorname{GN}\!\left(\sum_{\ell\in\{4,8,12\}} W_\ell * F_j^{(\ell)}\right),
\qquad T = W_t t,
\qquad \hat e = \operatorname{GELU}\bigl(W_e \operatorname{LN}(e)\bigr).
$$

With $\kappa=0$ when text is dropped during training and $\kappa=1$ otherwise, the residual updates in
[`FusionBlock`](../src/reform/plugin.py) are applied in this order. Cross-attention queries come from its first
argument. Keys and values come from the second. Image-to-text attention masks padded text tokens.

$$
\begin{aligned}
F_j &\leftarrow F_j + \operatorname{SA}(\operatorname{LN}(F_j)), \\
F_j &\leftarrow F_j + \kappa\operatorname{CA}(\operatorname{LN}(F_j);T), \\
F_j &\leftarrow F_j + \operatorname{MLP}(\operatorname{LN}(F_j)), \\
T &\leftarrow T + \operatorname{CA}(\operatorname{LN}(T);F_j).
\end{aligned}
$$

The FiLM projection gives channel-wise scale and offset $(\gamma_F,\beta_F)=W_f\hat e$. The text spatial
prior samples a learned map at each decoder pixel’s original-image coordinates $c_j(u)$.

$$
F_j \leftarrow F_j\odot (1+\kappa\gamma_F)+\kappa\beta_F,
\qquad \Pi = \operatorname{reshape}(W_p\hat e),
\qquad \rho_j(u) = \kappa\Pi\bigl(c_j(u)\bigr).
$$

Let $z_j=[D_j,X_j,\rho_j,c_j]$ concatenate the decoder features, pixel-stem features, spatial prior and
coordinates. The patch and error heads produce logits that the implementation upsamples to the patch size
before applying sigmoid $\sigma$. The stop-gradient operator $\operatorname{sg}$ isolates the reliability
head from the segmentation path. The presence head reads the sentence embedding independently.

$$
\begin{aligned}
P_j &= \sigma(\operatorname{upsample}(\operatorname{Head}(z_j))), \\
\hat E_j &= \sigma(\operatorname{upsample}(\operatorname{Head}_{\mathrm{rel}}(\operatorname{sg}(z_j)))), \\
\pi &= \sigma(\operatorname{MLP}(\operatorname{LN}(e))).
\end{aligned}
$$

The training objective combines the main and auxiliary segmentation terms, presence and reliability. The
segmentation term averages binary cross-entropy and soft Dice loss. The reliability head uses a binary
cross-entropy loss with continuous target $\bigl(\operatorname{sg}(P_j)-y_j\bigr)^2$ for reference mask $y_j$.

$$
\mathcal L = \mathcal L_{\mathrm{main}} + 0.4\mathcal L_{\mathrm{aux}}
            + 0.2\mathcal L_{\mathrm{presence}} + \mathcal L_{\mathrm{rel}}.
$$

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
the location prior and the count rule read these words. [Results](results.md) reports the ensemble with and without
these rules (79.74 / 82.33 with, 78.93 / 81.66 without).
