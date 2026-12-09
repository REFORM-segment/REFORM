# Released files

Hosted on the Hugging Face Hub ([REFORM-segment/REFORM](https://huggingface.co/REFORM-segment/REFORM)) and archived on
Zenodo ([doi:10.5281/zenodo.25025615](https://doi.org/10.5281/zenodo.25025615)), with identical files; licence CC-BY-NC-4.0
(`LICENSE-ARTIFACTS.md`). `scripts/download_artifacts.py` downloads and verifies them against
`reference/artifacts_sha256.txt` (per file for checkpoints, per folder for maps). From Zenodo, download the two
archives from the record and pass them with `--from-zip`:

```bash
python scripts/download_artifacts.py --from-zip reform_checkpoints_v1.0.0.zip reform_predictions_v1.0.0.zip
```

Archive checksums (sha256):

```
4aad98861ecc95ee711654ab67ec26060c55a4ca89dba70b81b546f3f6c34558  reform_checkpoints_v1.0.0.zip
56441b4b4c0574fde7967297f480f5a9f3735968b2b8c6a6279718660aa41a07  reform_predictions_v1.0.0.zip
```

## `reform_checkpoints_v1.0.0.zip` (721 MB)

```
checkpoints/<member>/<source>/best.pt         plug-in used by REFORM (highest source-validation proxy)
checkpoints/<member>/<source>/last.pt         last epoch (checkpoint ablation)
checkpoints/<member>/<source>/train_meta.json epochs, parameter counts, encoder fingerprints, best epoch
checkpoints/<member>/<source>/train_log.jsonl loss and validation score per epoch
```

16 plug-ins: members `biomedclip`, `open_pmc_clip`, `unimed_clip`, `pubmedclip` x sources `BUSI`, `Kvasir`, `ISIC`,
`BTMRI`. A checkpoint holds only the plug-in's parameters (`state`; the frozen VLM is not included), the epoch, the
validation score and the configuration sections `encoder`, `model` and `train`; it loads with
`torch.load(..., weights_only=True)`. 4.27 M (PubMedCLIP) and 4.32 M (BiomedCLIP) trainable parameters with fusion depth 2, 6.96 M (Open-PMC-CLIP, UniMed-CLIP) with depth 4.

## `reform_predictions_v1.0.0.zip` (722 MB)

```
predictions/<model>/<source>/<variant>/<dataset>_<split>/prob/<stem>.png   fused map, uint8, original resolution
predictions/<model>/<source>/<variant>/<dataset>_<split>/predictions.csv   presence, sentence used, similarities, patches
```

Models: the four members and `ensemble`; variant `learned` (the method) and, for `open_pmc_clip`, `uniform_rel`
(reliability ablation). Splits: the source's validation set and the test sets of its modality. These maps were
produced on the GPUs of the original runs; level 1 of `reproducibility.md` starts from them.
