#!/bin/bash
# Train an all-in-one model (options/train/allinone/train_<arch>_allinone.yml) on one GPU node.
#
# Usage (from the repo root, on comps0-3):
#   sbatch scripts/slurm/train_allinone.sbatch convir
#   sbatch -t 1-12:00:00 scripts/slurm/train_allinone.sbatch convir   # command-line -t overrides the default below
#   sbatch scripts/slurm/train_allinone.sbatch convir_v2 --force_yml name=debug_x train:total_iter=2000  # extra args
#       go to basicsr/train.py (keys must already exist in the YAML)
#
# --auto_resume: resubmitting the same command continues from the latest checkpoint (saved every 10k iters).
# The #SBATCH partition/constraint lines are for the UofT CS cluster: adapt them to yours. Logs go to logs/ (tracked,
# empty). Cluster rules: do not add --get-user-env or --export to this script (jobs fail to start).
#SBATCH --job-name=allinone
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
# GPUs with >=24 GB (full-size val images; ConvIR peak memory not yet measured).
#SBATCH --constraint=RTX_4090|RTX_A6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# Measured ~0.22 s/iter on an A6000 -> ~13.5 h for 200k incl. validation; 24 h leaves margin.
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
ARCH=${1:?usage: sbatch scripts/slurm/train_allinone.sbatch <restormer|convir|convir_v2> [train.py args...]}
shift
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}  # submit from the repo root

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

cd "$REPO"
source .venv/bin/activate
export PYTHONPATH=./:${PYTHONPATH:-}
export TORCH_HOME=${TORCH_HOME:-$REPO/.cache/torch}  # LPIPS AlexNet / VGG weights
export PYTHONUNBUFFERED=1

python basicsr/train.py -opt "options/train/allinone/train_${ARCH}_allinone.yml" --auto_resume "$@"
echo "finished at $(date)"
