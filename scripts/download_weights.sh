#!/bin/bash
# Download every pretrained file this project needs into experiments/pretrained_models/ (run from the repo root).
#
#   bash scripts/download_weights.sh            # PWC-Net + VGG19 + our trained all-in-one checkpoints
#   bash scripts/download_weights.sh --no-ours  # only the third-party weights (enough to train from scratch)
#
# 1. PWC-Net (sniklaus/pytorch-pwc, 'default' weights). SRModel uses it to align the unaligned GT frame to the output
#    (loss + metrics); training and testing fail without it.
# 2. VGG19 (torchvision ImageNet weights) for the perceptual loss of the v2 configs.
# 3. Our released ConvIR checkpoints (selected ones = EMA params + raw BatchNorm buffers), used by options/test/allinone/:
#      convir_baseline_70k.pth   authors' loss, selected checkpoint     (report Tab. 1/2 "ConvIR 70k")
#      convir_baseline_140k.pth  authors' loss, 140k, EMA weights       (report Tab. 2 / Fig. 7 broken outputs)
#      convir_baseline_200k.pth  authors' loss, final 200k, EMA weights (report Tab. 1 "ConvIR 200k")
#      convir_v2_a100_70k.pth    v2 loss, natural task mix (final)      (report Tab. 1/4 "v2")
#      convir_v2_a050_60k.pth    v2 loss, task sampling alpha = 0.5     (report Tab. 4)
#      convir_v2_a000_40k.pth    v2 loss, alpha = 0 (uniform over tasks) (report Tab. 4)
#    They are downloaded as one zip from CKPT_URL (override with: CKPT_URL=<url> bash scripts/download_weights.sh).
#    If the link does not work, download the zip by hand and unzip it into experiments/pretrained_models/surgclean_allinone/.
set -euo pipefail

CKPT_URL=${CKPT_URL:-"https://drive.google.com/file/d/1l-ns9ysJ8DKYr1b9PJZgy_y6LADmLqWA/view?usp=sharing"}
PWC_URL=http://content.sniklaus.com/github/pytorch-pwc/network-default.pytorch
VGG_URL=https://download.pytorch.org/models/vgg19-dcbb9e9d.pth
DEST=experiments/pretrained_models

fetch() {  # fetch <url> <output file>: skip if it already exists
  if [ -s "$2" ]; then echo "exists: $2"; return; fi
  mkdir -p "$(dirname "$2")"
  echo "downloading $1 -> $2"
  local ok=0
  if command -v wget >/dev/null; then wget -q --show-progress -O "$2.part" "$1" || ok=$?
  else curl -L --fail -o "$2.part" "$1" || ok=$?; fi
  if [ "$ok" != 0 ]; then
    rm -f "$2.part"
    echo "Download failed: $1. Check the URL (for CKPT_URL: is the file shared as 'Anyone with the link'?)," \
         "or download it by hand to $2" >&2
    exit 1
  fi
  mv "$2.part" "$2"
}

direct_url() {  # Google Drive share links (.../file/d/<id>/view, ...open?id=<id>) serve an HTML page, not the file:
  # rewrite them to the direct-download endpoint (confirm=t skips the large-file virus-scan page). Other URLs pass through.
  local id
  id=$(sed -nE 's#.*drive\.google\.com/(file/d/|open\?id=|uc\?.*id=)([A-Za-z0-9_-]+).*#\2#p' <<< "$1")
  if [ -n "$id" ]; then echo "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t"; else echo "$1"; fi
}

fetch "$PWC_URL" "$DEST/pwcnet/network-default.pytorch"
fetch "$VGG_URL" "$DEST/vgg19-dcbb9e9d.pth"

if [ "${1:-}" != "--no-ours" ]; then
  OURS=$DEST/surgclean_allinone
  if [ -s "$OURS/convir_v2_a100_70k.pth" ]; then
    echo "exists: $OURS"
  elif [[ "$CKPT_URL" == "<"* ]]; then
    echo "CKPT_URL is not set: download the checkpoint zip linked in README.md and unzip it into $OURS/" >&2
    exit 1
  else
    fetch "$(direct_url "$CKPT_URL")" "$OURS/checkpoints.zip"
    if ! unzip -tq "$OURS/checkpoints.zip" >/dev/null 2>&1; then
      rm -f "$OURS/checkpoints.zip"
      echo "The checkpoint download is not a zip file (probably an HTML page). Check that the link in CKPT_URL is shared" \
           "as 'Anyone with the link', or download the zip by hand and unzip it into $OURS/" >&2
      exit 1
    fi
    unzip -o -q "$OURS/checkpoints.zip" -d "$OURS" && rm "$OURS/checkpoints.zip"
  fi
  (cd "$OURS" && sha256sum -c SHA256SUMS)
fi
echo "done"
