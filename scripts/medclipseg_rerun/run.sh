#!/usr/bin/env bash
# Re-run MedCLIPSeg (official code and public seed-666 checkpoints) on the 14 test sets and write its
# official per-image Dice. Inference only; one GPU; about 40 minutes on an RTX 4090.
#
#   bash scripts/medclipseg_rerun/run.sh <work dir> <benchmark data root>
#
# Settings are MedCLIPSeg's own (configs/<dataset>.yaml: 224 px, 30 Monte-Carlo samples, latest checkpoint).
# The UniMed-CLIP backbone file that MedCLIPSeg loads (checkpoints/unimed_clip_vit_b16.pt) must be placed as
# described in MedCLIPSeg's README; its sha256 is checked below.
set -euo pipefail
WORK=$(realpath "$1"); DATA=$(realpath "$2"); HERE=$(dirname "$(realpath "$0")")
MEDCLIPSEG_COMMIT=31d2220
mkdir -p "$WORK/logs"
[ -d "$WORK/MedCLIPSeg/.git" ] || git clone -q https://github.com/HealthX-Lab/MedCLIPSeg.git "$WORK/MedCLIPSeg"
cd "$WORK/MedCLIPSeg" && git checkout -q $MEDCLIPSEG_COMMIT
pip install -r "$HERE/requirements.txt"
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
echo "bfdce18ca2473c56717d114f838d9fbd1601f3a4ca398d0e40d92f662a2f2842  checkpoints/unimed_clip_vit_b16.pt" | sha256sum -c -
bash "$HERE/download_checkpoints.sh" "$WORK/MedCLIPSeg"
declare -A SRC=([BUSI]=BUSI [BUSBRA]=BUSI [BUSUC]=BUSI [BUID]=BUSI [UDIAT]=BUSI \
 [Kvasir]=Kvasir [ColonDB]=Kvasir [ClinicDB]=Kvasir [CVC300]=Kvasir [BKAI]=Kvasir \
 [ISIC]=ISIC [UWaterlooSkinCancer]=ISIC [BTMRI]=BTMRI [BRISC]=BTMRI)
for D in BUSI BUSBRA BUSUC BUID UDIAT Kvasir ColonDB ClinicDB CVC300 BKAI ISIC UWaterlooSkinCancer BTMRI BRISC; do
  [ -d data/$D/Prompts_Folder ] || { echo "missing data/$D/Prompts_Folder in the MedCLIPSeg repository"; exit 1; }
  ln -sfn "$DATA/$D/Test_Folder" data/$D/Test_Folder
  python test.py --config-file configs/$D.yaml --output-dir outputs_medclipseg --source_dataset ${SRC[$D]} --seed 666 \
    > "$WORK/logs/test_$D.log" 2>&1
  python "$HERE/eval_compat.py" --config-file configs/$D.yaml --output-dir outputs_medclipseg --seed 666 | grep "Average DSC"
done
# Collect the per-image Dice in the format of reference/medclipseg_rerun/per_image_dsc.csv
python - "$WORK/MedCLIPSeg/outputs_medclipseg" "$WORK/per_image_dsc.csv" <<'PY'
import sys
from pathlib import Path
import pandas as pd
root, out = Path(sys.argv[1]), sys.argv[2]
rows = []
for d in ["BUSI","BUSBRA","BUSUC","BUID","UDIAT","Kvasir","ColonDB","ClinicDB","CVC300","BKAI","BTMRI","BRISC","ISIC","UWaterlooSkinCancer"]:
    x = pd.read_csv(root / d / "seg_results/seed666/test_Prompt-original.csv")
    rows += [{"dataset": d, "stem": Path(str(n)).stem, "dsc": v} for n, v in zip(x.Name, x.DSC)]
pd.DataFrame(rows).to_csv(out, index=False)
print(f"wrote {out} ({len(rows)} images)")
PY
