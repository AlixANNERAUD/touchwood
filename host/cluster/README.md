# Sweep of tap-localisation models on the CRIANN cluster

The sweep compares models with nested cross-validation. `scripts/sweep.py` runs it. `cluster/sweep.slurm` runs it as one Slurm job. `scripts/summarise_sweep.py` merges the results.

## What the sweep does

A **configuration** is:

- a subset of the boards A, B, C (7 subsets);
- the sensors: microphone, IMU, or both;
- the time differences between the boards: with or without (subsets of 2 boards or more only);
- the zone grid: 4 x 2 (default), 8 x 4 or 16 x 8 (option `--zones`);
- the model: `knn`, `rf` (random forest), `logreg`, `linsvm` (linear support vector machine) on handcrafted features, `cnn` (the small CNN of the project), or `cnn_aug` (the same CNN with training-only signal augmentation).

A **unit of work** is one configuration, one seed and one outer fold. Each unit writes one JSON file: accuracy, balanced accuracy, the confusion matrix, the chosen hyperparameters and the time.

The outer folds measure the accuracy. The inner folds choose the hyperparameters from the training part of the outer fold only. All folds are grouped by tap point: the two taps of one square never sit on both sides of a split. The folds are also stratified by zone. 
**The zone grid 16 x 8 is a special case. Its results do not measure the same thing as the other grids.** Each zone is one point, so grouping by point would hide every test zone from the training set. For this grid the folds group by tap. A point has 2 taps, so a test tap has its twin tap in the training set. The 16 x 8 results measure the recognition of an already seen square, not the localisation of a tap on an unseen square. Do not compare them with the 4 x 2 and 8 x 4 results. `summary.md` repeats this caveat next to every table that has a 16 x 8 row. The grid 16 x 8 also has these consequences:

- The sweep uses 2 outer folds (2 taps per point), and the training set of a fold holds 1 tap per zone.
- No inner folds are possible. The sweep takes the first combination of the hyperparameter grid and writes `inner_folds: 0` in the result file.
- The CNN does not run on this grid. It stops its training early on a validation set, and a training set with one tap per zone cannot give one. `--list` shows these configurations as left out by a rule.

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

The command prints the number of configurations, the configurations that are left out and why, the number of units, the time estimate for each model, and the number of units already done.

A requested configuration that the data cannot support stops the run with an error. Today `load_recordings` returns no IMU windows, so the IMU and "both" configurations stop the run. Request what the data has with `--sensors microphone`. Or give `--skip-missing` to leave the unsupported configurations out and run the others. The same holds for the time differences (`--time-differences without`) when a board has no onset times. `--list` shows the configurations that the data lacks and does not stop.

## Submit

```sh
cd ~/touchwood/host
sbatch cluster/sweep.slurm --data data/raw --output ~/sweep/run1
```

The job uses 2 nodes with 192 cores each. Each node runs one shard of the work list with 192 worker processes. Each worker uses one thread. The job asks for 2500 MB per CPU, 480 GB per node (see "Memory"). Every option after the script name goes to `sweep.py`. Add `--zones 4x2,8x4,16x8` to test more zone grids. Use the same options each time you submit for the same `--output` folder.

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

The job allows 3 hours. It starts no new unit after 9900 seconds (`STOP_AFTER_SECONDS`), so the running units end before the limit. The clock starts at the start of the batch script (`JOB_START`, passed to `sweep.py` as `--started-at`), so the 9900 seconds include the loading of the data and the computation of the features. Without `--started-at`, the clock starts when the `sweep.py` process starts. A unit that a time limit or a failure kills leaves no file: an atomic rename writes each result file.

When the job ends and units remain, submit the same command again:

```sh
cd ~/touchwood/host
sbatch cluster/sweep.slurm --data data/raw --output ~/sweep/run1
```

The job skips every unit that has a valid result file. A file that is partial or corrupt (for example after a crash of a node) does not count: its unit runs again. Use `--list` to see how many remain. A unit that failed prints `FAILED` in the log and leaves no file, so the next job runs it again. The job exits with code 1 if a unit failed.

## Collect the results

Copy the result folder to your computer, then merge it:

```sh
rsync -a aanne001@arctic.criann.fr:sweep/run1/ results/run1/
cd host
uv run python scripts/summarise_sweep.py results/run1
```

The command writes three files into the result folder:

- `units.csv`: one row for each unit;
- `configurations.csv`: the mean and the standard deviation of the accuracy for each configuration, sorted, with a `complete` column. The standard deviation is empty for a configuration with one unit;
- `summary.md`: the best configurations, and the comparisons 1 board against 2 against 3, microphone against IMU against both, and with against without time differences. The rankings and the comparisons use the complete configurations only (all outer folds and seeds done). The summary tells how many configurations it left out.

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
| `cnn_aug` | 97 (1 board, microphone), 216 (3 boards, microphone), 250 (3 boards, both sensors, time differences) |

The full grid with the grid 4 x 2 has 198 configurations and 2970 units (3 seeds, 5 outer folds). `--list` estimates about 33 hours on one thread, and about 99 percent of this time is the CNN models. With 384 workers the ideal time is about 5 minutes. Expect more in practice: the workers need about 1 minute to start, and the last CNN units run several minutes. With the grids 4 x 2, 8 x 4 and 16 x 8 the sweep has 528 configurations and 6732 units (no CNN model on 16 x 8), and `--list` estimates about 67 hours on one thread, so about 10 minutes of ideal time with 384 workers. The first cluster job (5742 units, all models except `cnn_aug`, 3 grids) took 19 minutes. The time limit of 3 hours is far away: the options `--seeds` and the hyperparameter grids in `GRIDS` can grow by a factor of 10 or more.

The cluster cores may be slower than the laptop. Measure with `--list` after the first job.

`--quick` runs 180 units on a laptop (3 boards, no IMU-only configuration, 3 outer folds, 1 seed). `--list` estimates about 29 minutes on one thread, so about 4 minutes with 8 workers. Its mean time per unit is 0.1 s (`knn`), 2.0 s (`rf`), 0.2 s (`logreg`), 0.15 s (`linsvm`), 73 s (`cnn`, 30 epochs at most) and 81 s (`cnn_aug`, 30 epochs at most).

## Memory

The sweep loads TensorFlow only in the processes that need it: `touchwood.sweep` and `touchwood.features` do not import `touchwood.dataset` or `touchwood.model` at the top level. A test checks this. Resident memory of one worker process, measured on the laptop with the synthetic dataset (5 MB):

| Worker | Resident memory |
|---|---|
| Before the change: the import of `touchwood.dataset` loads TensorFlow | 684 MB |
| Now, with a model of scikit-learn (no TensorFlow) | 172 MB |
| After a CNN unit (3 boards, both sensors, time differences), peak | 1266 MB |

A worker that runs a CNN unit loads TensorFlow once and keeps it. The CNN units come first in the work list (the longest units first), so expect all 192 workers of a node to load TensorFlow: 192 x 1.3 GB = 250 GB. Each worker also holds a copy of the dataset: add its size multiplied by 192. The job asks for `--mem-per-cpu=2500M`, so 480 GB per node, about twice the worst case and below the 740 GB of a node. The default of the account is 3500 MB per CPU. Raise `--mem-per-cpu` in `cluster/sweep.slurm` if the real dataset is large, and check the peak with `sacct -j <jobid> --format=JobID,MaxRSS,ReqMem` after the first job.

## Limitations

- The IMU windows must have 100 samples for the CNN. The loader gives the length. The CNN crops or pads other lengths. The handcrafted features assume the nominal rate of 952 Hz (`IMU_RATE_HZ` in `src/touchwood/features.py`).
- A tap without a shared time (NaN in `t_<board>`) gets the median time difference of the training taps for the handcrafted models, and zero (the mean) for the CNN.
- The CNN builds and traces a new model for each fit. This costs about 2 seconds per fit.
- The CNN trains with batches of 16 taps, at most 100 epochs (`--cnn-epochs`), and stops after 15 epochs without improvement on a validation set. The validation set is one fold of six of the training taps (about 17 percent), grouped by tap point and stratified by zone. If a zone has fewer than 6 taps in the training set, the number of folds is smaller and the validation set is larger. The training raises an error if even 2 folds are impossible. With batches of 32 and a patience of 10, the CNN stayed at chance level on 200 taps.
- See "What the sweep does" for the limits of the grid 16 x 8.
