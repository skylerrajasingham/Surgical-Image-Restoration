#!/bin/bash
# Train-vs-val fit sweep (E1 of the capacity-vs-loss diagnosis): evaluate identity + baseline EMA+rawBN checkpoints on
# one split, sequentially in a single job. Outputs results/fit_<split>_{identity,convir_<iter>}/ for
# scripts/analysis/plot_fit_curves.py.
#
# Usage (from the repo root, on comps0-3):
#   sbatch scripts/slurm/fit_sweep.sbatch train     # datasets/SurgClean_AllInOne/train_eval (193 train pairs)
#   sbatch scripts/slurm/fit_sweep.sbatch val       # datasets/SurgClean_AllInOne/val (193 pairs)
#   ITERS="10000 70000" sbatch scripts/slurm/fit_sweep.sbatch val
# The #SBATCH partition/constraint lines are for the UofT CS cluster: adapt them to yours. Logs go to logs/ (tracked,
# empty). Cluster rules: do not add --get-user-env or --export to this script (jobs fail to start).
#SBATCH --job-name=fit_sweep
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint=RTX_4090|RTX_A6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
SPLIT=${1:?usage: sbatch scripts/slurm/fit_sweep.sbatch <train|val>}
ITERS=${ITERS:-"10000 30000 70000 130000 200000"}
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}  # submit from the repo root
case "$SPLIT" in
  train) CONVIR=train_eval_convir_allinone_sweep; IDENT=train_eval_identity_allinone_sweep ;;
  val)   CONVIR=val_convir_allinone_sweep;        IDENT=val_identity_allinone ;;
  *) echo "split must be train or val"; exit 1 ;;
esac

echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cd "$REPO"
source .venv/bin/activate
export PYTHONPATH=./:${PYTHONPATH:-}
export TORCH_HOME=${TORCH_HOME:-$REPO/.cache/torch}  # LPIPS AlexNet / VGG weights
export PYTHONUNBUFFERED=1

python basicsr/test.py -opt "options/test/allinone/${IDENT}.yml" --force_yml name=fit_${SPLIT}_identity
for it in $ITERS; do
  python basicsr/test.py -opt "options/test/allinone/${CONVIR}.yml" --force_yml name=fit_${SPLIT}_convir_${it} \
    path:pretrain_network_g=experiments/allinone_convir_baseline/derived/ema_rawbn_${it}.pth path:param_key_g=params
done
echo "finished at $(date)"
