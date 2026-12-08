#!/bin/bash
# Val sweep for checkpoint selection: score experiments/<exp>/derived/ema_rawbn_<it>.pth (EMA params + raw BN buffers,
# from `scripts/analysis/bn_diagnostics.py --exp <exp> derive`) on the 193-image val set, sequentially in one job.
# Outputs results/<prefix>_<iter>/metrics_val_all.csv (no images) for scripts/analysis/select_checkpoint.py --prefix.
#
# Usage (from the repo root, on comps0-3):
#   sbatch scripts/slurm/val_sweep.sbatch allinone_convir_v2 val_sweep_v2a100
#   ITERS="40000 70000" sbatch scripts/slurm/val_sweep.sbatch allinone_convir_v2 val_sweep_v2a100
# Pick a prefix that is not a prefix of another sweep (select_checkpoint globs results/<prefix>_*).
# The #SBATCH partition/constraint lines are for the UofT CS cluster: adapt them to yours. Logs go to logs/ (tracked,
# empty). Cluster rules: do not add --get-user-env or --export to this script (jobs fail to start).
#SBATCH --job-name=val_sweep
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_4090|RTX_A6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
EXP=${1:?usage: sbatch scripts/slurm/val_sweep.sbatch <exp> <prefix>}
PREFIX=${2:?usage: sbatch scripts/slurm/val_sweep.sbatch <exp> <prefix>}
ITERS=${ITERS:-"10000 20000 30000 40000 50000 60000 70000 80000 90000 100000"}
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}  # submit from the repo root

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cd "$REPO"
source .venv/bin/activate
export PYTHONPATH=./:${PYTHONPATH:-}
export TORCH_HOME=${TORCH_HOME:-$REPO/.cache/torch}  # LPIPS AlexNet / VGG weights
export PYTHONUNBUFFERED=1

for it in $ITERS; do
  python basicsr/test.py -opt options/test/allinone/val_convir_allinone_sweep.yml --force_yml name=${PREFIX}_${it} \
    path:pretrain_network_g=experiments/${EXP}/derived/ema_rawbn_${it}.pth path:param_key_g=params
done
echo "finished at $(date)"
