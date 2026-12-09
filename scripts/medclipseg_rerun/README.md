# MedCLIPSeg re-run

The paper compares REFORM with MedCLIPSeg on the same test images. For that, MedCLIPSeg's official code
(commit `31d2220`) was run with its public seed-666 checkpoints and its own settings on all 14 test sets, and
its official evaluation (`utils/eval.py`) produced the per-image Dice in
`reference/medclipseg_rerun/per_image_dsc.csv`. The re-run reproduces MedCLIPSeg's published per-dataset
means within 0.07 Dice points.

| file | purpose |
|---|---|
| `run.sh` | clones the pinned commit, installs `requirements.txt`, downloads and verifies the checkpoints, runs inference and evaluation on all 14 test sets, writes `per_image_dsc.csv` |
| `download_checkpoints.sh` | the four public checkpoints at revision `69bfb8fbdb`, sha256-checked |
| `eval_compat.py` | runs the official `utils/eval.py` unchanged under NumPy 2 (restores the removed alias `np.Inf`; no number changes) |
| `requirements.txt` | the exact environment of the re-run (Python 3.12, torch 2.8.0 + CUDA 12.8, one RTX 4090) |

```bash
bash scripts/medclipseg_rerun/run.sh /path/to/work "$REFORM_DATA_ROOT"
cmp <(sort /path/to/work/per_image_dsc.csv) <(sort reference/medclipseg_rerun/per_image_dsc.csv)
```

MedCLIPSeg's prompt files must be present in its repository (`data/<dataset>/Prompts_Folder`, as shipped);
the test images are linked from the benchmark data. MedCLIPSeg samples 30 stochastic forward passes per
image with a fixed seed; on other GPU types the per-image values may differ in the last digit.
