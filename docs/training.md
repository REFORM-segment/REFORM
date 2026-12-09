# Training a plug-in

```bash
reform train --member open_pmc_clip --source Kvasir --out runs/checkpoints
```

One plug-in is trained per (VLM, source dataset) pair on the source **training** split only: 16 plug-ins for
the final ensemble. Fusion depth per VLM comes from `configs/members.yaml` (2 for BiomedCLIP and PubMedCLIP,
4 for Open-PMC-CLIP and UniMed-CLIP).

## Samples

Every training sample is a random patch of a training image (`augment.augment_patch`): with probability 0.3 the
whole image, otherwise a box covering 20-100 % of the image area with aspect ratio 3:4 to 4:3; rotation up to
±20° (p 0.5), horizontal flip (p 0.5), vertical flip (p 0.2); resized to 352 x 352 by an affine warp; then
brightness/contrast, hue/saturation, gamma, blur, noise and greyscale jitter. A coordinate map gives every output
pixel its position in the original image, so location words keep their meaning in a patch.

The random stream of sample i in epoch e is seeded by (seed, e, i), so the samples do not depend on the number of
data-loader workers.

## Modality-specific augmentation

Applied after the generic augmentation, to the patch appearance only (`augment.apply_modality_aug`, settings in
`train.dg_aug`): ultrasound: speckle, depth gain, gain field, resolution loss, JPEG; endoscopy: colour cast,
vignette, specular glare, motion blur, JPEG, resolution loss; dermoscopy: colour cast, illumination gradient,
vignette, resolution loss, JPEG; MRI: bias field, Rician noise, resolution loss. The values were fixed a priori.

## Text augmentation

With probability 0.3 the parsed clues are re-rendered in the source style with each clue dropped independently
(location 0.15, finding 0.3, others 0.5: clue dropout); otherwise, with probability 0.5, one of six word-dropout
paraphrases (each word dropped with probability 0.15; negations are never dropped) replaces the sentence. With
probability 0.1 the whole text contribution is removed (`text_drop`).

## Loss and optimisation

0.5 BCE + 0.5 soft Dice on the main output, plus 0.4 x the same on the auxiliary token-grid output; 0.2 x BCE of
the presence head (samples with dropped text excluded); 1.0 x BCE of the reliability head against the detached
squared error of the main output. AdamW, learning rate 2e-4, weight decay 0.05, 200 warm-up steps then cosine decay,
batch 16, mixed precision (float16), gradient clipping at 1.0 separately for the reliability head and the rest.
Epochs: Kvasir 50, BUSI 60, ISIC 40, BTMRI 20. Seed 0; `cudnn.benchmark` is on.

## Checkpoints

Every 2 epochs (and at the end) the plug-in is scored on the source validation set with a single whole-image
view at 352 px, the per-image expected-Dice cut and the presence gate (`train.ValProxy`). `best.pt` is the epoch
with the highest score (ties keep the earlier epoch); `last.pt` the final epoch. The final method uses `best.pt`;
`last.pt` is released for the checkpoint ablation. Each run also writes `train_meta.json` (sizes, parameter counts,
encoder fingerprints, best epoch) and `train_log.jsonl` (loss and validation score per epoch).

A plug-in trains in 2-11 minutes on one RTX 4090.
