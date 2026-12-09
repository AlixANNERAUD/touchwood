#!/bin/bash
# One CNN parity fit on the CRIANN cluster: trains one sweep unit and saves it for export.
#
# Use the clone ~/touchwood-parity (rsync of a worktree, data copied from ~/touchwood-dev):
#     cd ~/touchwood-parity/host
#     ~/.local/bin/uv sync --extra cpu
#     sbatch cluster/cnn_parity.slurm --configurations ABCD-both-time-4x2-cnn --seeds 0 --folds 0 \
#         --width 2 --learning-rate 0.01 --conditions knuckle --condition-alias finger=knuckle \
#         --export-directory ~/touchwood-parity-fit
# Everything after the script name goes to `scripts/cnn_parity.py`. Give `--export-directory`
# every time: it needs exactly one configuration, seed and fold.
# The account allows 1 running job: check `squeue -u $USER` before you submit.
#
#SBATCH --job-name=touchwood-cnn-parity
#SBATCH --account=m25206
#SBATCH --partition=ar_fin
#SBATCH --qos=q_ar_en_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
# One worker holds the dataset, one PyTorch fit (about 600 MB) and one Keras fit (about 1.3 GB).
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail

TOUCHWOOD_ROOT="${TOUCHWOOD_ROOT:-$HOME/touchwood-parity}"
cd "$TOUCHWOOD_ROOT/host"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
echo "options: $*"
exec .venv/bin/python scripts/cnn_parity.py --data data/raw --workers 1 "$@"
