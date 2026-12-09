#!/usr/bin/env bash
# Download MedCLIPSeg's public seed-666 checkpoints (licence CC-BY-NC-4.0) at a fixed revision and verify their sha256.
#   bash download_checkpoints.sh <MedCLIPSeg repository>
set -euo pipefail
cd "$1"
REV=69bfb8fbdb
declare -A SHA=(
 [BUSI]=14fe67e2145e18b42ea7a4a3c52b751ed34cffdf69c4189c98b7fd293c5e5b31
 [Kvasir]=dfc76ba75d0aa4b6ec8e05fee72909aa8b399baebc97ae9427cad70c4fc4df1c
 [BTMRI]=97afd5b837ab86c220f5fea9074e9585d8e4f86eb6a143d256e402d3e7932475
 [ISIC]=01ea091471b2be701eacb1f5ed104d7e1d9b7a10956756cb723a9381cbbeffb3 )
for S in BUSI Kvasir BTMRI ISIC; do
  d=outputs_medclipseg/$S/trained_models/seed666; mkdir -p $d; f=$d/MedCLIPSeg_unimedclip_ViT-B-16_latest.pth
  [ -f $f ] || { curl -sL --retry 5 -o $f.part "https://huggingface.co/TahaKoleilat/MedCLIPSeg/resolve/$REV/$S/trained_models/seed666/MedCLIPSeg_unimedclip_ViT-B-16_latest.pth" && mv $f.part $f; }
  echo "${SHA[$S]}  $f" | sha256sum -c -
done
