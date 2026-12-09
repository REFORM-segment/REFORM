# Frozen VLMs

| name | weights | image tower | text tower | licence |
|---|---|---|---|---|
| `biomedclip` | microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 | timm ViT-B/16 | PubMedBERT | MIT |
| `open_pmc_clip` | vector-institute/open-pmc-clip, loaded into the BiomedCLIP architecture | ViT-B/16 | PubMedBERT | MIT |
| `unimed_clip` | UzairK/unimed-clip-vit-b16, rebuilt with stock open_clip | ViT-B/16 (QuickGELU) | BiomedBERT, MLP projection | CC-BY-NC-4.0 |
| `pubmedclip` | sarahESL/PubMedCLIP, `PubMedCLIP_ViT32.pth` | OpenAI CLIP ViT-B/32 | CLIP text transformer | see model card |

`configs/vlms.yaml` pins the repository revision and the sha256 of every weight file, and the revision of the
BiomedBERT tokenizer and configuration (`d673b8835373c6fa116d6d8006b33d48734e305d`), which three of the VLMs name
without a revision. `scripts/download_vlms.py` downloads all files, checks them, and points the cache's `main`
reference of BiomedBERT at the pinned revision; `reform` loads offline and refuses to run if another revision would
be resolved.

## What is read

* Image tower: patch tokens after blocks 4, 8 and 12 (0-based taps 3, 7, 11) as feature maps on the token grid
  (22 x 22 for ViT-B/16 at 352 px, 11 x 11 for ViT-B/32).
* Text tower: the token states and the projected, L2-normalised sentence embedding.

The encoder input size is 352 px. The VLMs' absolute position embeddings are resampled to the larger grid by
timm's `resample_abs_pos_embed` (bicubic, antialiased), without learning; nothing else changes. The resampling runs
on the device the VLM is loaded on; see `reproducibility.md` for its effect on CPU runs.

## Verified identity

`train_meta.json` of every released plug-in records the sha256 fingerprint of the frozen encoder before and after
training (identical in all 16 training runs). Loaded with this repository, BiomedCLIP, Open-PMC-CLIP and
PubMedCLIP reproduce exactly the fingerprints recorded on the original training hosts at their native input size,
and UniMed-CLIP those recorded at 352 px.
