#!/bin/bash
# Nested cross-validation sweep on the CRIANN cluster: one job, one `sweep.py` shard per node.
#
# Submit from the host folder of the repository:
#     cd ~/touchwood/host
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
# Memory: TensorFlow keeps about 850 MB in a worker after each CNN unit, so a worker that runs many
# CNN units fills the node (job 3416440 was stopped by the out-of-memory killer). sweep.py replaces
# each worker process after one unit (--units-per-worker 1), so a worker holds at most one CNN unit:
# about 1.8 GB on the first session. With 192 workers the worst case is about 350 GB. 3500 MB per
# CPU (the default of the account) gives 672 GB per node and fits in the 740 GB of a node. Each
# worker also holds a copy of the dataset.
#SBATCH --mem-per-cpu=3500M
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log

set -euo pipefail

TOUCHWOOD_ROOT="${TOUCHWOOD_ROOT:-$HOME/touchwood}"
# Start of the job, in seconds since the epoch. The clock of the time budget starts here, so the
# budget includes the loading of the data and the computation of the features.
JOB_START="$(date +%s)"
# The job starts no new unit after this many seconds from JOB_START, so that the running units end
# before the time limit of 10800 s. A unit takes about 10 minutes at most.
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
