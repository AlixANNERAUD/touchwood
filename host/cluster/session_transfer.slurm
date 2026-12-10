#!/bin/bash
# Session-transfer experiment on the CRIANN cluster: one job on one node.
#
#     cd ~/touchwood/host
#     sbatch cluster/session_transfer.slurm --output ~/session-transfer/run1
# Another clone: add `--export=ALL,TOUCHWOOD_ROOT=<clone>` before the script name.
# Everything after the script name goes to `scripts/session_transfer.py`. Give `--output` every time.
# Submit the same command again to continue after a stop: finished tasks are skipped.
# The account allows 1 running job: do not submit while a sweep job runs.
#
#SBATCH --job-name=touchwood-session-transfer
#SBATCH --account=m25206
#SBATCH --partition=ar_fin
#SBATCH --qos=q_ar_en_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
# A worker holds the inputs of each board set and one model. A `cnn` worker also loads PyTorch.
#SBATCH --mem-per-cpu=2000M
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail

TOUCHWOOD_ROOT="${TOUCHWOOD_ROOT:-$HOME/touchwood}"
cd "$TOUCHWOOD_ROOT/host"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST: $SLURM_CPUS_PER_TASK workers"
echo "options: $*"
exec .venv/bin/python scripts/session_transfer.py --data data/raw --workers "$SLURM_CPUS_PER_TASK" "$@"
