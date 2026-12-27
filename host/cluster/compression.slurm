#!/bin/bash
# Compression experiment on the CRIANN cluster: training, int8 export and report, one job on one node.
#
# Install the two environments before you submit the job (see `cluster/README.md` for the first one):
#     cd ~/touchwood/host
#     ~/.local/bin/uv sync --project firmware-export --group export
#     sbatch cluster/compression.slurm ~/compression/run1
# The first argument is the output folder. The next arguments go to `compression.py train`.
# Submit the same command again to continue after a stop: finished fits are skipped.
# The account allows 1 running job: do not submit while a sweep job runs.
#
#SBATCH --job-name=touchwood-compression
#SBATCH --account=m25206
#SBATCH --partition=ar_fin
#SBATCH --qos=q_ar_en_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
# One worker for each seed and fold: 3 seeds and 5 folds.
#SBATCH --cpus-per-task=15
#SBATCH --mem-per-cpu=3500M
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail

TOUCHWOOD_ROOT="${TOUCHWOOD_ROOT:-$HOME/touchwood}"
output="$(realpath -m "${1:?give the output folder}")"
shift
cd "$TOUCHWOOD_ROOT/host"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

.venv/bin/python scripts/compression.py train --data data/raw --output "$output" --workers "$SLURM_CPUS_PER_TASK" "$@"
firmware-export/.venv/bin/python scripts/compression.py export --output "$output" --workers "$SLURM_CPUS_PER_TASK"
.venv/bin/python scripts/compression.py report --output "$output"
