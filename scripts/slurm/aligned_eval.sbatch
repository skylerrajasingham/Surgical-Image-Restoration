#!/bin/bash
# Run scripts/analysis/aligned_eval.py once per line of a spec file (each line = its arguments; '#' lines skipped).
# Usage (from the repo root, on comps0-3): sbatch scripts/slurm/aligned_eval.sbatch <spec file on /w or in the repo>
# Cluster rules: do not add --get-user-env or --export to this script (jobs fail to start).
#SBATCH --job-name=aligned_eval
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_4090|RTX_A6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/w/20261/srajasin/ci_project/jobs/logs/%x_%j.out
set -euo pipefail
SPEC=${1:?usage: sbatch scripts/slurm/aligned_eval.sbatch <spec file>}
cd /h/460/srajasin/dev/ci_project
source .venv/bin/activate
export PYTHONPATH=./:${PYTHONPATH:-} TORCH_HOME=/w/20261/srajasin/ci_project/torch-cache PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
grep -v '^\s*#' "$SPEC" | grep -v '^\s*$' | while read -r line; do
  echo ">>> $line"
  # shellcheck disable=SC2086
  python scripts/analysis/aligned_eval.py $line < /dev/null
done
echo "finished at $(date)"
