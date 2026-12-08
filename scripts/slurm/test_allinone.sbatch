#!/bin/bash
# Evaluate on the all-in-one test sets with options/test/allinone/<stem>.yml on one GPU node.
#
# Usage (from the repo root, on comps0-3):
#   sbatch scripts/slurm/test_allinone.sbatch test_identity_allinone
#   sbatch scripts/slurm/test_allinone.sbatch test_convir_allinone
#   # another checkpoint: extra args are passed to basicsr/test.py (keys must already exist in the YAML)
#   sbatch scripts/slurm/test_allinone.sbatch test_convir_allinone --force_yml \
#       name=test_allinone_convir_140k \
#       path:pretrain_network_g=experiments/allinone_convir_baseline/models/net_g_140000.pth
#
# Outputs: results/<name>/ (log, metrics_<set>.csv per image, visualization/<set>/).
# The #SBATCH partition/constraint lines are for the UofT CS cluster: adapt them to yours. Logs go to logs/ (tracked,
# empty). Cluster rules: do not add --get-user-env or --export to this script (jobs fail to start).
#SBATCH --job-name=test_allinone
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
# Full-size test images; 24 GB+ like training.
#SBATCH --constraint=RTX_4090|RTX_A6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
STEM=${1:?usage: sbatch scripts/slurm/test_allinone.sbatch <test yml stem> [test.py args...]}
shift
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}  # submit from the repo root

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

cd "$REPO"
source .venv/bin/activate
export PYTHONPATH=./:${PYTHONPATH:-}
# LPIPS/AlexNet weights; keep caches off the home quota
export TORCH_HOME=${TORCH_HOME:-$REPO/.cache/torch}  # LPIPS AlexNet / VGG weights
export PYTHONUNBUFFERED=1

python basicsr/test.py -opt "options/test/allinone/${STEM}.yml" "$@"
echo "finished at $(date)"
