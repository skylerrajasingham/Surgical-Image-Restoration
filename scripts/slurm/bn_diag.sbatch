#!/bin/bash
# ConvIR BatchNorm diagnostics on one GPU node (see scripts/analysis/bn_diagnostics.py):
# BN recalibration of params_ema (variant c) + output range before clamping on the broken test images.
# Usage: sbatch scripts/slurm/bn_diag.sbatch
# The #SBATCH partition/constraint lines are for the UofT CS cluster: adapt them to yours. Logs go to logs/ (tracked,
# empty). Cluster rules: do not add --get-user-env or --export to this script (jobs fail to start).
#SBATCH --job-name=bn_diag
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_4090|RTX_A6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}  # submit from the repo root
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
cd "$REPO"
source .venv/bin/activate
export PYTHONPATH=./:${PYTHONPATH:-}
export TORCH_HOME=${TORCH_HOME:-$REPO/.cache/torch}  # LPIPS AlexNet / VGG weights
export PYTHONUNBUFFERED=1

D=scripts/analysis/bn_diagnostics.py
M=experiments/allinone_convir_baseline/models
BROKEN200="defog_00000295 defog_10000353 desmoke_00000548 defog_00000220 desmoke_00000105"
BROKEN140="defog_00000077 desmoke_10001128 desplash_00000011"
OK="defog_00000017 desmoke_00000063"

python $D recalib --iters 60000 130000 200000
for key in params_ema params; do
  echo "== 200k $key"; python $D rawrange --ckpt $M/net_g_200000.pth --key $key --imgs $BROKEN200 $OK || true
  echo "== 140k $key"; python $D rawrange --ckpt $M/net_g_140000.pth --key $key --imgs $BROKEN140 $OK || true
done
echo "finished at $(date)"
