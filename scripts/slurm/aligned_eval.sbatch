#!/bin/bash
# Run scripts/analysis/aligned_eval.py once per line of a spec file (each line = its arguments; '#' lines skipped).
# Usage (from the repo root, on comps0-3): sbatch scripts/slurm/aligned_eval.sbatch scripts/slurm/specs/<name>.spec
# The #SBATCH partition/constraint lines are for the UofT CS cluster: adapt them to yours. Logs go to logs/ (tracked,
# empty). Cluster rules: do not add --get-user-env or --export to this script (jobs fail to start).
#SBATCH --job-name=aligned_eval
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_4090|RTX_A6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
SPEC=${1:?usage: sbatch scripts/slurm/aligned_eval.sbatch <spec file>}
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"  # submit from the repo root
source .venv/bin/activate
export PYTHONPATH=./:${PYTHONPATH:-} TORCH_HOME=${TORCH_HOME:-$PWD/.cache/torch} PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
grep -v '^\s*#' "$SPEC" | grep -v '^\s*$' | while read -r line; do
  echo ">>> $line"
  # shellcheck disable=SC2086
  python scripts/analysis/aligned_eval.py $line < /dev/null
done
echo "finished at $(date)"
