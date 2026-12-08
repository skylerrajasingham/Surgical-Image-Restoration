#!/bin/bash
# Downstream depth (Depth Anything 3) on the all-in-one test set: degraded input vs. restored outputs.
#
# Usage (from the repo root, on comps0-3):
#   sbatch scripts/slurm/depth_eval.sbatch --run test_allinone_convir_selected_70000
#   sbatch scripts/slurm/depth_eval.sbatch --run test_allinone_convir_selected_70000 --limit 6   # smoke test
# Args are passed to scripts/depth/depth_eval.py. Outputs: results/depth_da3/ (metrics_<source>.csv, pred/, vis/).
# Then on the login node: python scripts/depth/summarize_depth.py
# The #SBATCH partition/constraint lines are for the UofT CS cluster: adapt them to yours. Logs go to logs/ (tracked,
# empty). Cluster rules: do not add --get-user-env or --export to this script (jobs fail to start).
#SBATCH --job-name=depth_eval
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_4090|RTX_A6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}  # submit from the repo root

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

cd "$REPO"
source .venv/bin/activate
export PYTHONPATH=./:${PYTHONPATH:-}
# keep model caches off the home quota (DA3 weights come from the Hugging Face hub)
export TORCH_HOME=${TORCH_HOME:-$REPO/.cache/torch}  # LPIPS AlexNet / VGG weights
export HF_HOME=${HF_HOME:-$REPO/.cache/huggingface}  # Depth Anything 3 weights
export PYTHONUNBUFFERED=1
export DA3_LOG_LEVEL=WARN

python scripts/depth/depth_eval.py "$@"
echo "finished at $(date)"
