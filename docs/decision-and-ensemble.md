# Ensemble and decision layer

## Ensemble

```bash
reform ensemble --predictions runs/predictions --out runs/predictions/ensemble
```

The ensemble map is the mean of the four members' maps (each with its own per-image prompt choice on the test
sets) and its presence the mean of their presence probabilities (`reform/ensemble.py`). The decision layer is then
derived on the ensemble's own source-validation maps, exactly as for a single model. `--weights` gives per-source
member weights (used only by the per-modality variant in `ablations.md`).

## Decision layer (per image)

1. Presence gate: an empty mask if the presence probability is below 0.5.
2. Calibration (per source, if kept): p' = sigmoid(a · logit(p) + b), fitted by logistic regression on 4,096 random
   pixels per validation image (equal weight per image, seed 0).
3. Location rule (if kept): p' = p · (1 − α + α · Z), Z the maximum of Gaussians (standard deviation 0.25 of the image
   side) centred on the zones named in the sentence; α per source.
4. Per-image expected-Dice cut on a copy with long side 256: rank q1 ≥ q2 ≥ … and keep the k pixels maximising
   2 Σ_{i≤k} q_i / (k + Σ_i q_i); the threshold q_k is applied to the full-resolution map. With the size rule, only cuts
   whose area lies in the [q05, q95] area range of the stated size word (from source training masks,
   `reference/size_priors.json`) are allowed.
5. Count rule (if kept): keep the N connected components with the largest probability mass when the sentence states N.

## Choices on validation data (`decision.val_decisions`)

Per source: keep calibration only if it raises that source's validation Dice; choose α from {0, 0.25, 0.5, 0.75}
(ties to the smaller). Then each of the count, size and location rules is kept only if adding it alone raises the
mean validation Dice over the four sources (equal weight). The choices of the final models
(`reference/results/<model>/decisions.json`):

| model | rules kept | calibration | α (BUSI, Kvasir, BTMRI, ISIC) | validation Dice |
|---|---|---|---|---|
| BiomedCLIP | count, location | Kvasir, BTMRI | 0.5, 0.5, 0.75, 0 | 84.88 |
| Open-PMC-CLIP | count, location | Kvasir, BTMRI, ISIC | 0.75, 0.5, 0.75, 0 | 85.26 |
| UniMed-CLIP | count, size, location | BTMRI | 0.5, 0.5, 0.75, 0 | 84.27 |
| PubMedCLIP | count, location | Kvasir, BTMRI, ISIC | 0.75, 0.5, 0.75, 0.25 | 84.09 |
| Ensemble (final) | count, location | BTMRI, ISIC | 0.5, 0.5, 0.75, 0 | 86.17 |
