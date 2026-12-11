# Data

REFORM is evaluated on MedCLIPSeg's single-source domain-generalisation benchmark: four modalities, each with one
source dataset for training and its test split plus unseen target datasets for testing.

| modality | source (train / val / test) | unseen targets (test) |
|---|---|---|
| breast ultrasound | BUSI | BUSBRA, BUSUC, BUID, UDIAT |
| colonoscopy | Kvasir-SEG | CVC-ColonDB, CVC-ClinicDB, CVC-300, BKAI |
| brain MRI | BTMRI | BRISC |
| dermoscopy | ISIC | UWaterloo skin cancer |

The 14 test sets have 3,648 images ([dataset configuration](../configs/data.yaml)). Each plug-in trains on its
source dataset's training split. Source validation data are used for checkpoint selection, patch policies, and
decision-rule fitting. The same test sets were used throughout development. The manuscript discloses that earlier
test results informed choices about the threshold, retained components, per-image prompts, and the reported
ensemble. The parser also drew on target training sentences. See the [evaluation guide](evaluation-and-statistics.md)
for how the reported intervals and duplicate checks should be interpreted.

## Download

The downloader and the CLI use `data/medclipseg` by default when run from the repository root.
To use a different location, set `REFORM_DATA_ROOT` before downloading and keep the same value
when running the method.

```bash
export REFORM_DATA_ROOT="$PWD/data/medclipseg"
python scripts/download_data.py
```

In PowerShell, set the path with `$env:REFORM_DATA_ROOT = "$PWD/data/medclipseg"`. Use
`--datasets Kvasir CVC300` for the [README example](../README.md#run-a-trained-plug-in).

The [MedCLIPSeg dataset archives](https://huggingface.co/datasets/TahaKoleilat/MedCLIPSeg#download-the-datasets)
provide the benchmark images, masks, and prompts under CC BY-NC 4.0. The upstream card describes
MedCLIPSeg’s 16-dataset study, which also included chest X-ray (QaTa-COV19) and pancreas ultrasound (EUS).
The REFORM downloader selects the 14 archives in the table above at the revision pinned in
[`configs/data.yaml`](../configs/data.yaml), verifies each ZIP by SHA-256, and checks the number of test
images after extraction.

## Layout

```
$REFORM_DATA_ROOT/<dataset>/{Train,Val,Test}_Folder/{img,label}/
$REFORM_DATA_ROOT/<dataset>/Prompts_Folder/{Train_text,Val_text,Test_text_original}.xlsx
```

Each spreadsheet lists `Image`, `Description` and `Ground Truth`. `reform.data.read_split` reads one split
sorted by image name (as MedCLIPSeg's loader) and normalises whitespace in the sentences. Reference masks are
binarised at grey value > 127. Each image's id `<dataset>/<split>/<stem>` seeds its random patches.

## Sentences

One sentence per image, as in MedCLIPSeg's protocol. For colonoscopy and breast ultrasound the sentences are the
templates of Poudel et al. (MIDL 2024), whose count, size and location words were computed from the reference
masks by the dataset creators. REFORM's text parser (`reform/text.py`) was written with the training sentences of
the source and target datasets in view (text only).

## Duplicates

`scripts/find_duplicates.py` searches exact and near-duplicate images between test sets of a modality, within
test sets, and between test sets and their source's training and validation splits
(`reference/duplicate_pairs.csv`). 54 of the 60 CVC-300 test images are pixel-identical to CVC-ColonDB test
images; 105 BTMRI and 3 ISIC test images are exact copies of source training or validation images (384 BTMRI,
125 BRISC, 16 BUSI, 3 ISIC and 1 Kvasir with near copies). The paper's sensitivity analyses remove these images
(`docs/evaluation-and-statistics.md`).
