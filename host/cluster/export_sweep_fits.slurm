#!/bin/bash
# Int8 export of the CNN fits that a sweep saved (`--save-fits`): one job, one process for each fit.
#
# Install the export environment before you submit the job:
#     cd ~/touchwood/host
#     ~/.local/bin/uv sync --project firmware-export --group export
#     sbatch cluster/export_sweep_fits.slurm ~/sweep/fits ~/sweep/int8
# Everything after the script name goes to `scripts/export_sweep_fits.py`, which skips finished fits.
# To change the repository folder: `sbatch --export=ALL,TOUCHWOOD_ROOT=/path ...`.
#
#SBATCH --job-name=touchwood-int8
#SBATCH --account=m25206
#SBATCH --partition=ar_fin
#SBATCH --qos=q_ar_en_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem-per-cpu=3500M
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail

TOUCHWOOD_ROOT="${TOUCHWOOD_ROOT:-$HOME/touchwood}"
cd "$TOUCHWOOD_ROOT/host"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=none \
    firmware-export/.venv/bin/python scripts/export_sweep_fits.py --workers "$SLURM_CPUS_PER_TASK" "$@"
