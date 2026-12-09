#!/bin/bash
# Nested cross-validation sweep on the CRIANN cluster: one job, one `sweep.py` shard per node.
#
# Install the CPU extra before you submit the job:
#     cd ~/touchwood/host
#     ~/.local/bin/uv sync --extra cpu
#     sbatch cluster/sweep.slurm --output ~/sweep/run1
# Everything after the script name goes to `scripts/sweep.py`. Give `--output` every time.
# Submit the same command again to continue after the time limit: finished units are skipped.
#
# The limits of the account (measured): at most 1 running job, 2 nodes and 384 CPUs per job,
# 3 hours. A job array does not help: only 1 job of the array runs at a time.
#
# To use one node, submit with `sbatch --nodes=1 --ntasks=1 cluster/sweep.slurm ...`.
# To change the repository folder: `sbatch --export=ALL,TOUCHWOOD_ROOT=/path ...`.
#
#SBATCH --job-name=touchwood-sweep
#SBATCH --account=m25206
#SBATCH --partition=ar_fin
#SBATCH --qos=q_ar_en_cpu
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=192
# The default PyTorch backend uses the CPU extra. The Keras backend is available with
# --cnn-backend keras. TensorFlow retains about 850 MB per CNN unit in a Keras worker.
# The sweep replaces each CNN worker after one unit by default. Each worker also holds
# a copy of the dataset. At 192 workers, 3500 MB per CPU requests 672 GB per node.
#SBATCH --mem-per-cpu=3500M
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail

TOUCHWOOD_ROOT="${TOUCHWOOD_ROOT:-$HOME/touchwood}"
# Start of the job, in seconds since the epoch. The clock of the time budget starts here, so the
# budget includes the loading of the data and the computation of the features.
JOB_START="$(date +%s)"
# The deadline stops new submissions after 9900 s by default. This leaves 900 s for
# running units before the job time limit.
STOP_AFTER_SECONDS="${STOP_AFTER_SECONDS:-9900}"

cd "$TOUCHWOOD_ROOT/host"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST: $SLURM_NTASKS shard(s), $SLURM_CPUS_PER_TASK workers each"
echo "options: $*"

# One task per node. Each task runs one shard with one worker process per core.
# The single quotes delay the expansion of the variables to the task, which knows its own SLURM_PROCID.
srun --ntasks="$SLURM_NTASKS" --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=none \
    bash -c '
        exec .venv/bin/python scripts/sweep.py \
            --shard "$SLURM_PROCID" --shards "$SLURM_NTASKS" \
            --workers "$SLURM_CPUS_PER_TASK" --stop-after "$0" --started-at "$1" "${@:2}"
    ' "$STOP_AFTER_SECONDS" "$JOB_START" "$@"
