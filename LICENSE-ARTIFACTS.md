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
