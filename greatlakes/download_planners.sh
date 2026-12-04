#!/bin/bash
# Code + weights for FPD-Drive and CLOVER, pinned to the commits recorded in METHODS_NOTES.md.
#   bash greatlakes/download_planners.sh
# Goes to ~/rob535/upstream (code) and ~/rob535/checkpoints (weights). About 1.5 GB plus the CLOVER release files.
set -euo pipefail
U=$HOME/rob535/upstream; C=$HOME/rob535/checkpoints
mkdir -p $U $C/fpd_drive $C/clover $C/dinov2_vits14_reg4
pin() {  # repo-url dir commit
  [ -d $U/$2/.git ] || git clone -q $1 $U/$2
  git -C $U/$2 fetch -q origin $3 2>/dev/null || true
  git -C $U/$2 -c advice.detachedHead=false checkout -q $3 && echo "$2 @ $(git -C $U/$2 rev-parse --short HEAD)"
}
pin https://github.com/CountNemoChan/FPD-Drive.git FPD-Drive 79bfad7c77c936138d14f8ecea0b3a55f6d563ff
pin https://github.com/valeoai/DrivoR.git DrivoR fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a   # NAVSIM-v1 fork FPD-Drive needs
pin https://github.com/WilliamXuanYu/CLOVER.git CLOVER 6aba8b7b08a6b2cdba1ecee9325e51a544dd64c3

dl() { [ -f "$2" ] || curl -fL --retry 5 -o "$2" "$1"; }
# FPD-Drive (NAVSIM v1 weights only), checked against the publisher's SHA256SUMS
H=https://huggingface.co/countnemochan/FPD-Drive-ckpt/resolve/main
dl $H/SHA256SUMS $C/fpd_drive/SHA256SUMS
dl $H/base_v1.pt $C/fpd_drive/base_v1.pt
dl $H/pro_v1.pt  $C/fpd_drive/pro_v1.pt
( cd $C/fpd_drive && grep -E ' \*?(base|pro)_v1\.pt$' SHA256SUMS | sha256sum -c - )
# DINOv2 ViT-S/14-reg4 backbone (both planners), checked against the hash recorded in METHODS_NOTES.md
dl https://huggingface.co/timm/vit_small_patch14_reg4_dinov2.lvd142m/resolve/main/model.safetensors $C/dinov2_vits14_reg4/model.safetensors
echo "dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d  $C/dinov2_vits14_reg4/model.safetensors" | sha256sum -c -
mkdir -p $U/CLOVER/weights/vit_small_patch14_reg4_dinov2.lvd142m
ln -sf $C/dinov2_vits14_reg4/model.safetensors $U/CLOVER/weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors
# CLOVER: every file attached to the latest GitHub release. No published hash -> record ours.
API=https://api.github.com/repos/WilliamXuanYu/CLOVER/releases/latest
curl -fsSL $API -o $C/clover/release.json
python3 - "$C/clover/release.json" > $C/clover/assets.txt <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("#", r["tag_name"], r.get("published_at", ""))
for a in r["assets"]:
    print(a["browser_download_url"], a["size"])
PY
cat $C/clover/assets.txt
grep -v '^#' $C/clover/assets.txt | while read url size; do dl "$url" "$C/clover/$(basename "$url")"; done
( cd $C/clover && sha256sum $(grep -v '^#' assets.txt | awk '{print $1}' | xargs -n1 basename) | tee SHA256_local.txt )
echo
echo "Done. Code in $U, weights in $C. Paste this whole output to Claude (it records the CLOVER release + hashes)."
du -sh $C/fpd_drive $C/clover $C/dinov2_vits14_reg4
