# Third-party code and models

| Component | Where | Origin | Licence |
|---|---|---|---|
| Per-image Dice (empty-mask rules, 4-decimal rounding) | `src/reform/decision.py` (`medclipseg_dsc`) | re-implementation of MedCLIPSeg `utils/eval.py`, commit `31d2220` (github.com/HealthX-Lab/MedCLIPSeg) | MedCLIPSeg's licence; behaviour reproduced, no code copied |
| Benchmark data layout and loader order | `src/reform/data.py` | MedCLIPSeg's data release and loader | data: CC-BY-NC-4.0 |
| UniMed-CLIP architecture | `src/reform/encoders.py` (`load_unimed_clip`) | rebuilt with stock open_clip following the authors' `model.py` (github.com/mbzuai-oryx/UniMed-CLIP) | code: see the UniMed-CLIP repository; weights: CC-BY-NC-4.0 |
| Open-PMC-CLIP checkpoint reader | `src/reform/encoders.py` (`load_open_pmc_clip`) | reads the authors' checkpoint into the BiomedCLIP open_clip architecture | MIT (weights) |
| PubMedCLIP loader | `src/reform/encoders.py` (`load_pubmedclip`) | official checkpoint in OpenAI-CLIP format, built with open_clip | see the model card |
| open_clip, timm, transformers | dependencies | | MIT / Apache-2.0 / Apache-2.0 |
| KaTeX 0.19.1 | `docs/assets/katex-0.19.1/` | [KaTeX release distribution](https://github.com/KaTeX/KaTeX/releases/tag/v0.19.1) | [MIT](docs/assets/katex-0.19.1/LICENSE) |
| MedCLIPSeg evaluation under NumPy 2 | `scripts/medclipseg_rerun/eval_compat.py` | runs MedCLIPSeg's `utils/eval.py` unchanged after restoring `np.Inf` | MedCLIPSeg's licence |
| Expected-Dice threshold | `src/reform/decision.py` (`ed_cut`) | the ratio-of-expectations approximation (Nowozin, CVPR 2014) in the manner of RankDice (Dai and Li, 2023) | own implementation |
