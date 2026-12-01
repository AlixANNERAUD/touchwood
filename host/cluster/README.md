# Sweep of tap-localisation models on the CRIANN cluster

The sweep compares models with nested cross-validation. `scripts/sweep.py` runs it. `cluster/sweep.slurm` runs it as one Slurm job. `scripts/summarise_sweep.py` merges the results.

## What the sweep does

A **configuration** is:

- a subset of the boards A, B, C (7 subsets);
- the sensors: microphone, IMU, or both;
- the time differences between the boards: with or without (subsets of 2 boards or more only);
- the zone grid: 4 x 2 (default), 8 x 4 or 16 x 8 (option `--zones`);
- the model: `knn`, `rf` (random forest), `logreg`, `linsvm` (linear support vector machine) on handcrafted features, or `cnn` (the small CNN of the project).

A **unit of work** is one configuration, one seed and one outer fold. Each unit writes one JSON file: accuracy, balanced accuracy, the confusion matrix, the chosen hyperparameters and the time.

The outer folds measure the accuracy. The inner folds choose the hyperparameters from the training part of the outer fold only. All folds are grouped by tap point: the two taps of one square never sit on both sides of a split. The folds are also stratified by zone. The zone grid 16 x 8 is a special case: each zone is one point, so grouping by point would hide every test zone from the training set. For this grid the folds group by tap. Only 2 taps exist per point, so the test taps of a point are the only taps of that zone that the model does not see.

The data access is in `load_raw` in `src/touchwood/sweep.py`. `--data synthetic` generates a stand-in dataset that has the shape of the first session. It is not a result.

## Before the first job

On the cluster, the repository is in `~/touchwood` and the environment is in `~/touchwood/host/.venv`.

```sh
cd ~/touchwood
git pull
cd host
~/.local/bin/uv sync
```

Check the work list without running it:

```sh
.venv/bin/python scripts/sweep.py --list --data data/raw --output ~/sweep/run1
```

The command prints the number of units, the time estimate for each model, and the number of units already done.

## Submit

```sh
cd ~/touchwood/host
sbatch cluster/sweep.slurm --data data/raw --output ~/sweep/run1
```

The job uses 2 nodes with 192 cores each. Each node runs one shard of the work list with 192 worker processes. Each worker uses one thread. Every option after the script name goes to `sweep.py`. Add `--zones 4x2,8x4,16x8` to test more zone grids. Use the same options each time you submit for the same `--output` folder.

The account allows 1 running job per user. A job array does not help. Do not submit a second job while one runs.

To use one node: `sbatch --nodes=1 --ntasks=1 cluster/sweep.slurm --output ~/sweep/run1 ...`.

## Follow

```sh
squeue -u $USER                       # state of the job
tail -f touchwood-sweep-<jobid>.log   # the log is in the folder where you submitted
find ~/sweep/run1 -name '*.json' | wc -l   # number of finished units
```

The log has one line for every 25 finished units, with the estimated time left.

## Continue after the time limit

The job allows 3 hours. It starts no new unit after 9900 seconds (`STOP_AFTER_SECONDS`), so the running units end before the limit. A unit that a time limit or a failure kills leaves no file: an atomic rename writes each result file.

When the job ends and units remain, submit the same command again:

```sh
cd ~/touchwood/host
sbatch cluster/sweep.slurm --data data/raw --output ~/sweep/run1
```

The job skips every unit that has a result file. Use `--list` to see how many remain. A unit that failed prints `FAILED` in the log and leaves no file, so the next job runs it again. The job exits with code 1 if a unit failed.

## Collect the results

Copy the result folder to your computer, then merge it:

```sh
rsync -a aanne001@arctic.criann.fr:sweep/run1/ results/run1/
cd host
uv run python scripts/summarise_sweep.py results/run1
```

The command writes three files into the result folder:

- `units.csv`: one row for each unit;
- `configurations.csv`: the mean and the standard deviation of the accuracy for each configuration, sorted;
- `summary.md`: the best configurations, and the comparisons 1 board against 2 against 3, microphone against IMU against both, and with against without time differences.

To merge folders from several runs, give all of them: `summarise_sweep.py results/run1 results/run2 --output results/all`.

## Time estimate

`--list` prints the number of units and an estimate. The estimate comes from `SECONDS_PER_FIT` in `src/touchwood/sweep.py`. After a first job, `--list` also prints the measured mean time of each model.

Measured on a laptop (one thread per unit, synthetic dataset of 256 taps, grid 4 x 2, default options: 5 outer folds, 3 inner folds):

| Model | Seconds per unit |
|---|---|
| `knn` | 0.1 |
| `rf` | 2 to 4 |
| `logreg` | 0.1 to 0.2 |
| `linsvm` | 0.1 to 0.4 |
| `cnn` | 62 (1 board, microphone), 149 (3 boards, microphone), 183 (3 boards, both sensors, time differences) |

The full grid with the grid 4 x 2 has 165 configurations and 2475 units (3 seeds, 5 outer folds). It needs about 13.8 hours on one thread, and 97 percent of this time is the CNN. With 384 workers the ideal time is 2.1 minutes. Expect about 10 minutes in practice: the workers need about 1 minute to start, and the last CNN units run 3 to 5 minutes. With the grids 4 x 2, 8 x 4 and 16 x 8 the sweep has 5940 units and needs about 33 hours on one thread, so about 6 minutes of ideal time with 384 workers. The time limit of 3 hours is far away: the options `--seeds` and the hyperparameter grids in `GRIDS` can grow by a factor of 10 or more.

The cluster cores may be slower than the laptop. Measure with `--list` after the first job.

`--quick` runs 150 units on a laptop (3 boards, no IMU-only configuration, 3 outer folds, 1 seed). With 8 workers it takes 5 minutes. Its mean time per unit is 0.1 s (`knn`), 2.0 s (`rf`), 0.2 s (`logreg`), 0.15 s (`linsvm`) and 73 s (`cnn`, 30 epochs at most).

## Limitations

- The IMU windows must have 100 samples for the CNN. The loader gives the length. The CNN crops or pads other lengths. The handcrafted features assume the nominal rate of 952 Hz (`IMU_RATE_HZ` in `src/touchwood/features.py`).
- A tap without a shared time (NaN in `t_<board>`) gets the median time difference of the training taps for the handcrafted models, and zero (the mean) for the CNN.
- The CNN builds and traces a new model for each fit. This costs about 2 seconds per fit.
- The CNN trains with batches of 16 taps, at most 100 epochs (`--cnn-epochs`), and stops after 15 epochs without improvement on 15 percent of the training taps (grouped by tap point). With batches of 32 and a patience of 10, the CNN stayed at chance level on 200 taps.
- The grid 16 x 8 has 2 taps per zone. The sweep uses 2 outer folds for it, and the training set of a fold holds 1 tap per zone. No inner folds are possible: the sweep takes the first combination of the hyperparameter grid and writes `inner_folds: 0` in the result file.
