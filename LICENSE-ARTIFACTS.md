# Licence of the released files (not of the code)

The source code in this repository is licensed under the Apache License 2.0 (`LICENSE`).

The released **trained plug-ins** (`reform_checkpoints_*.zip`) and **fused probability maps**
(`reform_predictions_*.zip`), and the result files under `reference/` that list per-image values of the
benchmark, are licensed under **Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)**,
https://creativecommons.org/licenses/by-nc/4.0/.

Why non-commercial: the plug-ins were trained on, and the maps computed from, the MedCLIPSeg benchmark data,
which are distributed under CC-BY-NC-4.0, and one of the four frozen VLMs (UniMed-CLIP) is released under
CC-BY-NC-4.0. The plug-ins are only usable together with the frozen VLMs, each under its own licence:

| VLM | licence stated by its authors |
|---|---|
| BiomedCLIP | MIT |
| Open-PMC-CLIP | MIT |
| PubMedCLIP | see its model card |
| UniMed-CLIP | CC-BY-NC-4.0 |

The benchmark data are not redistributed here; `scripts/download_data.py` fetches them from their source.

## What the licences allow

| material | licence | research and other non-commercial use | commercial use |
|---|---|---|---|
| source code, configurations, scripts, documentation | Apache-2.0 | yes | yes, under the Apache-2.0 terms (keep the licence and `NOTICE`) |
| trained plug-ins, fused maps, per-image result files | CC-BY-NC-4.0 | yes, including copying, redistribution and modification, with attribution (cite the paper, `CITATION.cff`) | no |
| frozen VLMs and benchmark data (not part of this release) | their own licences (`THIRD_PARTY_NOTICES.md`) | as their licences allow | not for UniMed-CLIP or the benchmark data |

A model built for commercial use would need its own training on data and VLMs whose licences permit it; the code
allows this, the released plug-ins and maps do not.
