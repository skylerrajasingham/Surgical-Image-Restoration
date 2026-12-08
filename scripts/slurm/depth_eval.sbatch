#!/bin/bash
# Downstream depth (Depth Anything 3) on the all-in-one test set: degraded input vs. restored outputs.
#
# Usage (from the repo root, on comps0-3):
#   sbatch scripts/slurm/depth_eval.sbatch --run test_allinone_convir_selected_70000
#   sbatch scripts/slurm/depth_eval.sbatch --run test_allinone_convir_selected_70000 --limit 6   # smoke test
# Args are passed to scripts/depth/depth_eval.py. Outputs: results/depth_da3/ (metrics_<source>.csv, pred/, vis/).
# Then on the login node: python scripts/depth/summarize_depth.py
# Cluster rules: do not add --get-user-env or --export to this script (jobs fail to start).
#SBATCH --job-name=depth_eval
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_4090|RTX_A6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/w/20261/srajasin/ci_project/jobs/logs/%x_%j.out

set -euo pipefail
REPO=/h/460/srajasin/dev/ci_project

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

cd "$REPO"
source .venv/bin/activate
export PYTHONPATH=./:${PYTHONPATH:-}
# keep model caches off the home quota (DA3 weights come from the Hugging Face hub)
export TORCH_HOME=/w/20261/srajasin/ci_project/torch-cache
export HF_HOME=/w/20261/srajasin/ci_project/hf-cache
export PYTHONUNBUFFERED=1
export DA3_LOG_LEVEL=WARN

python scripts/depth/depth_eval.py "$@"
echo "finished at $(date)"
