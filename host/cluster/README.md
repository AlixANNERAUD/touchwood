# Sweep of tap-localisation models on the CRIANN cluster

The sweep compares models with nested cross-validation. `scripts/sweep.py` runs it. `cluster/sweep.slurm` runs it as one Slurm job. `scripts/summarise_sweep.py` merges the results.

## What the sweep does

A **configuration** is:

- a nonempty subset of the recorded boards (15 subsets for four boards);
- the sensors: microphone, IMU, or both;
- the time differences between the boards: with or without (subsets of 2 boards or more only);
- the time-difference normalisation: none (default), per tap or both (option `--time-difference-normalisation`, see "Time-difference normalisation");
- the zone grid: 4 x 2 (default), 8 x 4 or 16 x 8 (option `--zones`);
- the model (see "Models");
- the training fraction: 1 (default) or less (option `--train-fractions`, see "Learning curve").

A **unit of work** is one configuration, one seed and one outer fold, held-out session or held-out condition. Each unit writes one JSON file with accuracy, balanced accuracy, the confusion matrix, the chosen hyperparameters and the time.

### Models

| Model | Inputs | Classifier | Hyperparameters that the inner folds choose |
|---|---|---|---|
| `knn` | handcrafted features, time differences | nearest neighbours | number of neighbours, weights |
| `rf` | handcrafted features, time differences | random forest | features of a split, size of a leaf |
| `logreg` | handcrafted features, time differences | logistic regression | `C` |
| `linsvm` | handcrafted features, time differences | linear support vector machine | `C` |
| `cnn` | signal windows, time differences | the small CNN of the project | width, learning rate |
| `cnn_aug` | as `cnn`, with augmentation of the training taps only | as `cnn` | as `cnn` |
| `cnn_hybrid` | as `cnn`, plus the handcrafted features as one more input of the head | as `cnn` | as `cnn` |
| `cnn_hybrid_aug` | as `cnn_hybrid`, with augmentation of the fit taps | as `cnn` | as `cnn` |
| `cnn_points` | as `cnn` | as `cnn`, trained on tap points and scored on zones | as `cnn` |
| `cnn_hybrid_points` | as `cnn_hybrid` | as `cnn_hybrid`, trained on tap points and scored on zones | as `cnn` |
| `riemann` | covariance matrices of the signal windows, time differences | logistic regression | `C`, the grid of `logreg` |

The default model list does not contain `cnn_hybrid`, `cnn_hybrid_aug`, `cnn_points` and `cnn_hybrid_points`. Select them with `--models`. The hybrid models were a help for the small first dataset. With the two sessions and the PyTorch trainer, `cnn` is better (see `RESULTS.md`).

The handcrafted features are in `src/touchwood/features.py`. The hybrid models standardise them with the training-tap statistics. `cnn_hybrid_aug` computes these features again on each batch of augmented signal windows. It uses the same windows for the CNN inputs and uses the original statistics to standardise the features.

The point models learn one class per 10 cm square in the fit taps. The main and auxiliary classifiers learn the same point labels. The zone score is the sum of the probabilities for its fit points. The zone with the highest score is the prediction. Early stopping and learning-rate reduction use zone accuracy on the validation taps.

The CNN uses PyTorch by default. Use `--cnn-backend keras` for a comparison or to continue an older Keras sweep. Each result records the selected backend in `cnn_backend`. A CNN result without that field uses Keras. The sweep checks existing CNN results when you resume. The summary requires one backend across all CNN results that it merges.

Use `--cnn-widths 1,1.5,2 --cnn-learning-rates 0.003,0.01` to replace both lists for every CNN model. You can also replace one list. The default widths are 0.5 and 1.0, or 0.5 with `--quick`. The default learning rates are 0.001 and 0.003 in both modes. Each result records the grid in `cnn_grid`. The sweep checks the grid of existing CNN results when you resume. The summary requires the same grid in all CNN results that it merges. Older files use the default grid for their mode.

`riemann` uses, for each board, the covariance matrix of a time-delay embedding of the microphone window (8 lags, so 8 x 8) and the covariance matrix of the 6 axes of the IMU window (6 x 6). It removes the mean of each window first. No covariance crosses two boards or two sensors. The shrinkage is very small (1e-6), with the diagonal of the matrix as its target: the eigenvalues of the audio matrices go down to a few millionths of their mean, and a larger shrinkage would erase them. A reference matrix, the log-Euclidean mean of the training taps of each fit, maps each matrix to a vector: the upper triangle of `log(R^-1/2 C R^-1/2)` (the tangent space at `R`). The vectors and the time differences then go to logistic regression.

### Time-difference normalisation

`--time-difference-normalisation` changes the time columns of every model that uses time differences: the handcrafted models, `riemann` and the scalar inputs of the CNN models.

| Value | Time columns for N boards |
|---|---|
| `none` (default) | the N - 1 differences in ms to the first board |
| `per-tap` | N values: the arrival times of one tap, standardised across its boards |
| `both` | the N - 1 differences, then the N per-tap values |

The per-tap vector holds the zero of the first board and the N - 1 differences. The sweep subtracts the mean of this vector and divides by its standard deviation (plus 1e-9). So a common factor on all differences of a tap, for example a change of the wave speed, does not change the values. The choice of the first board does not change them either. Xiao et al. 2025 (arXiv 2501.18393) also normalise each vector of time differences, but with another formula: they divide it by its Euclidean norm. As they define it, the vector holds the zero of the anchor sensor, the sensor that the wave reaches first.

Limitations:

- The normalisation removes the size of the differences. `both` keeps it.
- A tap with a very small spread of its differences gets values of the same size as any other tap. Its values then come mostly from timing noise. The code has no floor for the spread. With the boards ABC, the median spread (standard deviation of the 3 values) is 0.54 ms, 24 of 1921 knuckle taps have less than 0.1 ms, and the minimum is 0.004 ms.
- With 3 boards, the 3 values of a tap have 1 degree of freedom. With 4 boards, they have 2.
- With 2 boards, the values only give the sign of the difference.
- A tap with a missing time has no per-tap values. The models fill them like missing differences.

The models still standardise each column over the training taps after this step (`rf` needs no standardisation). The augmentation adds its time jitter in ms, before the normalisation.

The option is part of the unit key: `time` becomes `time_per_tap` or `time_both`. So runs with different values can use the same output folder. Configurations without time differences do not change. `summary.md` shows each normalisation on its own rows and a paired comparison with `none`. `double_tap_analysis.py` shows each configuration on its own, but its mean rows include every configuration of a model. Give it one normalisation at a time.

### Learning curve

`--train-fractions 0.25,0.5,0.75,1.0` adds one configuration for each fraction. With a fraction below 1, each unit trains on a random part of the tap points of its outer training part:

- about that fraction of the points, and at least one point of each zone, stratified by zone;
- whole points: the two taps of a square stay together;
- the same points for configurations with the same eligible taps, zone grid, seed, outer fold and fraction;
- before the inner loop and before the validation split of the CNN. The outer test fold never changes.

A unit with the fraction 1 has the same key, path and scores as before the option existed. So the existing result files stay valid and the sweep skips them. A unit with a smaller fraction has the suffix `-fraction0.25` (for example) in its key. Each result file records `train_fraction` and `n_train`, the number of training taps.

Two cases follow from a small training set:

- On the grid 8 x 4, the fraction 0.25 leaves one point in each zone (the floor of one point per zone makes it about 31 percent of the points, 64 training taps). The inner folds then group by tap, not by point: with point groups, each inner test zone would be new to the model, and all hyperparameters would score 0. The result file records this in `inner_grouping`, and the learning-curve table shows it as `inner_by_tap`. Each inner test tap then has its twin tap (same point) in the inner training part, so the inner score measures the recognition of a seen point and favours weak regularisation (a small k, a large C). The outer test fold stays grouped by point, so the reported accuracy is not affected by this bias, only the choice of the hyperparameters.
- The CNN models do not run in this case. The inner loop would need a fit set and a validation set with the same zones, from one tap per zone. `--list` shows these configurations as left out by a rule.

The grid 16 x 8 has no fraction below 1: each zone is one point, so no smaller training set keeps whole points and every zone. `--list` shows this too.

On the grid 8 x 4 with the fraction 0.5, some zones keep only one point. When such a point is in the validation fold of the CNN, its taps go back to the fit taps, so the final fit sees every zone of the training part; the early stop then uses fewer zones. When such a point is in an inner test fold, the model has never seen its zone, so the inner scores are lower than the outer scores and the choice of the hyperparameters is weaker.

### Training band

`--train-exclude-band CM` removes from the training data the taps whose point is `CM` cm or less from an internal zone border. The test taps do not change. The sweep computes the borders from the zone grid and the 160 x 80 cm table. The point `p<column>_<row>` is at x = 5 + 10 x column cm and y = 5 + 10 x row cm (`DATASET.md`). The table edges are not borders.

- The option removes the taps from the training part of each outer fold, and from the training part of each inner fold. The CNN draws its validation set for the early stop from the remaining taps.
- The folds are the folds of a sweep without the option. The test part of each outer fold and of each inner fold keeps all its taps, so the inner folds choose the hyperparameters on the same kind of taps as the outer folds measure.
- `n_train` counts the remaining taps. Each result file also records `train_exclude_band`. A sweep does not resume a folder with another value.
- The command stops if the band removes every tap of a zone.

On the 4 x 2 grid, `--train-exclude-band 5` removes the points next to a border: 68 of the 128 points. A corner zone keeps 9 of its 16 points, and a middle zone keeps 6. The check that stops the command covers the outer folds only. The command does not check the inner folds.

## Cross-validation

The outer folds measure the accuracy. The inner folds choose the hyperparameters from the training part of the outer fold only. All folds are grouped by tap point: the two taps of one square never sit on both sides of a split. The folds are also stratified by zone.

**The zone grid 16 x 8 is a special case. Its results do not measure the same thing as the other grids.** Each zone is one point, so grouping by point would hide every test zone from the training set. The folds group by tap, so a square can appear in both the training and test sets. The 16 x 8 results measure the recognition of an already seen square. Do not compare them with the 4 x 2 and 8 x 4 results. `summary.md` repeats this caveat next to the tables with 16 x 8 within-session results. With one session of two taps per point, the grid also has these consequences:

- The sweep uses 2 outer folds (2 taps per point), and the training set of a fold holds 1 tap per zone.
- No inner folds are possible. The sweep takes the first combination of the hyperparameter grid and writes `inner_folds: 0` in the result file.
- No CNN model runs on this grid. A CNN stops its training early on a validation set, and a training set with one tap per zone cannot give one. `--list` shows these configurations as left out by a rule.

With more eligible taps per square, the sweep can use more outer folds and choose hyperparameters with inner folds. The sweep still leaves out CNN configurations on this grid.

The data access is in `load_raw` in `src/touchwood/sweep.py`. `--data synthetic` generates a stand-in dataset that has the shape of the first session. It is not a result.

### Held-out recording session

The loader uses the recording folder name as the session name of each tap. It loads each session with its own boards. A configuration can use a tap only if every selected board recorded it and supplied the requested sensor windows. If session 1 has A, B and C and session 2 adds D, subsets of A, B and C can use both sessions. Subsets with D can use only session 2.

The default sweep pools the eligible taps. Taps with the same label in different sessions stay together on grids that group by point. The default unit keys stay the same. Use a new output folder when you add recordings to the input of an existing run. The old keys still match, even if the eligible taps change.

Use `--test-session` to test on every eligible tap from one session. The other sessions supply the training taps. If either side has no tap recorded by all selected boards, the sweep leaves that configuration out and `--list` gives the reason. The inner folds and the validation set for CNN early stopping use only training taps and group by point. There are no outer folds. Each configuration and seed has one unit. The key ends in `seed<seed>-test-session-<name>`. This mode uses the full training set and rejects `--train-fractions`.

Each result in either mode records `n_train`, `n_test`, `train_sessions` and `test_sessions`.

```sh
.venv/bin/python scripts/sweep.py --data data/raw --output ~/sweep/held-out \
    --test-session 20261208_table1_s2 --zones 4x2,8x4,16x8
```

With two sessions, repeat the command with `--test-session 20261201_table1_s1` to evaluate the reverse direction. Both directions can use the same output folder. Keep the input sessions fixed when you resume a run. Adding another training session changes the training data and reuses the same keys.

The grid 16 x 8 tests new recordings at the same squares. Both taps from each test square stay in the held-out session. Each training zone still has only one point. Point-grouped inner folds would leave out entire zones, so the sweep uses the first hyperparameter combination. It leaves out the CNN models because point-grouped validation cannot supply taps from known zones.

Session 1 measures time differences from host arrival times. Session 2 uses USB start-of-frame sync frames. Results with time differences include the effect of this clock change along with any other change between the sessions. The sweep uses the time differences as the loader supplies them.

### Tap conditions and confidence

The loader reads each take's condition from the matching label and stamp in the session's `takes.csv`. A missing condition has the value `unknown`. By default, the sweep uses all conditions except `none`. The current two sessions include 256 `screwdriver_handle` taps out of 2177 taps. The loader skips noise takes.

Use `--conditions knuckle,finger` to select the hand taps. For taps recorded as knuckle only, use `--conditions knuckle`. The operator thinks the taps recorded as `finger` in session 1 were knuckle taps and is uncertain. To include those taps under that assumption, use `--conditions knuckle --condition-alias finger=knuckle`. You can give one alias per recorded condition, and each tap uses at most one alias. Use recorded names as alias sources. Use the effective names in `--conditions` and `--test-condition`.

With `--min-confidence medium`, the sweep keeps medium and high confidence taps. With `high`, it keeps high confidence taps. The default `low` keeps every grade. Taps without a grade have the value `ungraded` and pass every threshold. All 256 taps in session 1 have a grade (234 high, 21 medium, 1 low). In the current data, only the 167 guided taps in session 2 are ungraded.

Use `--test-condition` to test on every eligible tap of one condition. The other selected conditions supply the training taps. The inner folds and the validation set for CNN early stopping use only training taps and group by point. The rules for a grid with one training point per zone are the same as for `--test-session`. Each configuration and seed has one unit. The key ends in `seed<seed>-test-condition-<name>`. This mode uses the full training set and rejects `--test-session` and `--train-fractions`.

```sh
.venv/bin/python scripts/sweep.py --data data/raw --output ~/sweep/held-out-handle \
    --conditions knuckle,screwdriver_handle --condition-alias finger=knuckle \
    --test-condition screwdriver_handle
```

Use `--conditions knuckle --train-extra-conditions screwdriver_handle` to add handle taps for training. Give distinct effective names for the primary and extra conditions. Aliases and the minimum confidence apply to both. The outer folds, inner folds and CNN validation split use only the primary conditions. At each split, an extra tap can join training if its point is in the training part and absent from the held-out part. This rule also applies to tap-grouped folds, such as those on the 16 x 8 grid. The sweep prints a warning for these grids. The option has no effect in a fold where every training point also has a held-out tap. The option works with all models and excludes both `--test-session` and `--test-condition`.

Each result records the effective training and test conditions and the selection options. Use a new output folder when you change `--conditions`, `--train-extra-conditions`, `--condition-alias` or `--min-confidence`. The sweep and the summary stop if the recorded selection options differ. Result files without these options use the defaults. When you merge results, use folders with the same recordings.

### Double-tap evaluation

In the labels file for a continuous take, a run of exactly two consecutive rows for one square forms a pair. The loader identifies pairs before it drops taps. A pair counts only if both taps have the required windows, pass the filters and occur in the same test set. In particular, tap-grouped outer folds can split a pair. The guided takes do not supply pairs.

The sweep computes one prediction per pair from the mean class probabilities of its taps. The linear support vector machine uses the mean decision scores. The result file records `double_tap_accuracy`, `n_double_tap_pairs` and `single_tap_accuracy_on_pairs`. If there are no complete pairs in the test set or the model supplies no class scores, the file records `double_tap_skip_reason` and leaves the accuracies null. Existing result files are still valid. Use a fresh output folder to compute this metric for units that already have result files.

#### Scores of the test taps

Add `--save-scores` to the `sweep.py` command (to the `sbatch` command, which passes the options on) to store the class scores of every test tap in each result file. Give the option to every shard of the sweep. Without the option, the format of the files does not change. A result file without scores does not count as done when the option is on: its unit runs again and replaces the file. The summary reads files with and without scores.

The file gets one key, `test_scores`. It holds columns of the same length, one entry per test tap: `session`, `take_label`, `take_stamp`, `tap` (the position of the tap within its take, counted from 0 over the taps that the loader returns, before the condition and confidence filters), `point` (the tap point label), `tap_pair` (the pair number within the take, or -1), `zone` (the true zone) and `scores` (one row per tap, one column per zone in zone order, rounded to 4 decimals). `score_kind` is `probability`, or `decision_function` for the linear support vector machine, which gives margins. For a zone that is absent from the training part, a probability is 0 and a margin is the row minimum minus 1. The file stores the scores of all test taps, not only the taps of a pair, because the analysis needs other taps of the same point. The identity of a tap does not change with the filters of the sweep. It can change when the loader changes (for example a new rule that drops taps), so compare files only from one version of the loader. A unit with 633 test taps and 8 zones gives a file of about 90 kB.

#### Saved fits and the int8 export

`--save-fits DIRECTORY` keeps the final fit of each CNN unit, the fit that gives its test scores. The option implies `--save-scores` and requires the PyTorch backend. A CNN unit without a complete saved fit does not count as done: it runs again. The other models save nothing.

The fit of a unit is in `DIRECTORY/<configuration>/seed<seed>-fold<fold>/`:

| File | Content |
|---|---|
| `fit.pt` | The weights and the shape of the model |
| `calibration.npz` | The inputs of the fit taps, for the calibration of the quantisation |
| `test.npz` | The inputs of the test taps, in the order of `test_scores` |
| `result.json` | The result of the unit, with the identity and the float scores of each test tap. The sweep writes this file last: without it, the fit is not complete |

A fit of four boards with both sensors takes about 33 MB.

`cluster/export_sweep_fits.slurm` runs `scripts/export_sweep_fits.py`, which exports each saved fit to int8 and scores its test taps, with one process for each fit. It runs in the export environment:

```sh
cd ~/touchwood/host
~/.local/bin/uv sync --project firmware-export --group export
sbatch cluster/sweep.slurm --data data/raw --output ~/sweep/float --models cnn --save-fits ~/sweep/fits
sbatch cluster/export_sweep_fits.slurm ~/sweep/fits ~/sweep/int8
```

The int8 folder has the layout of a sweep output. Each file is the result of the float unit, with these changes: `test_scores`, the accuracies and the confusion matrix come from the int8 model. The file also records `quantisation`, `float_accuracy` and `tflite_bytes` (the size of each part). The analysis tools read the folder as they read a sweep output. The script first checks that the reloaded float fit gives the stored float scores, so a misaligned fit fails. It skips the fits that have an int8 result. The result files do not record the interpreter, so use a new output folder for results from before the change to the builtin kernels.

The int8 interpreters of the export and prediction code use the LiteRT builtin kernels without default delegates. The builtin kernels requantise with two roundings, like the firmware kernels. The calibration of the quantiser still uses XNNPACK. This changes some scales by about one float32 step and no zero point. The default LiteRT interpreter enables XNNPACK and can produce different int8 values. The nanoglia parity script reports this XNNPACK result separately as a diagnostic.

#### Analysis of the double tap

```sh
cd host
uv run python scripts/double_tap_analysis.py results/run1 --output results/double-tap
```

The command reads the result folders (give several to merge them) and writes `report.md`, `accuracy_coverage.png` and `configurations.csv` into the output folder. For each model it gives the best configuration (highest single-tap accuracy on the pairs) and the mean over the configurations. The best row is chosen on the test taps, so it is optimistic. The row `mean of N` is the unbiased comparison between models. Units of a held-out session or condition form separate configurations. The command stops if the result files used different tap selection options (`--conditions`, `--condition-alias`, `--min-confidence`). It reports three things:

- The accuracy of four fusions of the two taps of a pair: mean of the probabilities (equal to the double-tap accuracy of the sweep, except for the linear support vector machine: the sweep averages its margins, the analysis averages the softmax of the margins), product of the probabilities (sum of the log probabilities, with a floor of 0.0001 for each probability), the tap with the higher top probability, and the mean after temperature scaling. The temperature of a unit is fitted on the test taps and labels of the other outer folds of the same seed. It never uses a label of the own fold. Those taps were scored by other models that did not train on them, so their scores resemble the scores of new taps. A unit without another fold (a held-out session or condition) has no temperature, and the temperature column stays empty.
- Rejection when the two taps disagree: the share of pairs with different top classes, the accuracy of the agreeing pairs, and the accuracy of all pairs when a disagreeing pair asks for a third tap. The third tap is another test tap of the same tap point and session in the same unit. The analysis averages over all candidates. It fuses the three taps by majority vote, then with the best fusion of the configuration. A pair without a candidate stays at two taps. The report gives the expected number of taps per input.
- Rejection on low confidence: the accuracy of the accepted pairs when the threshold on the top fused score accepts at least 100, 95, 90 and 80 % of the pairs. The figure draws accuracy against coverage for the best configuration of each model.

Limits of the analysis. The simulated third tap can come from any take of the same point and session, so it is less correlated with the pair than a real third tap that a user taps right after the pair: the gain from the third tap is optimistic. A point lies whole in one fold only when the folds group by point; with the zone grid 16 x 8 (folds by tap) a pair can have no candidate. The best fusion is the best of four on the test items, so its accuracy is a little optimistic. The linear support vector machine gives margins: the first three fusions apply a softmax of temperature 1 to them, so these numbers depend on the scale of the margins. The accuracies pool the pairs of all seeds, so the units are not independent (see `summarise_sweep.py`).

## Before the first job

On the cluster, the repository is in `~/touchwood` and the environment is in `~/touchwood/host/.venv`.

```sh
cd ~/touchwood
git pull
cd host
~/.local/bin/uv sync --extra cpu
```

Check the work list without running it:

```sh
.venv/bin/python scripts/sweep.py --list --data data/raw --output ~/sweep/run1
```

The command prints the number of configurations, the configurations that are left out and why, the number of units, the time estimate for each model, and the number of units already done.

Use `--boards ABCD,ABC,ABD` to select these three board subsets. With `--quick`, an explicit board list replaces the usual subset restriction.

A requested configuration that the data cannot support stops the run with an error. For example, recordings without IMU data cannot support the IMU and "both" configurations. Request what the data has with `--sensors`, or give `--skip-missing` to leave the unsupported configurations out and run the others. The same holds for the time differences (`--time-differences without`) when a board has no onset times. `--list` shows the configurations that the data lacks and does not stop.

## Submit

```sh
cd ~/touchwood/host
sbatch cluster/sweep.slurm --data data/raw --output ~/sweep/run1
```

The job uses 2 nodes with 192 cores each. Each node runs one shard of the work list with 192 worker processes. Each worker uses one thread. The job asks for 3500 MB per CPU, 672 GB per node (see "Memory"). Every option after the script name goes to `sweep.py`. Add `--zones 4x2,8x4,16x8` to test more zone grids.

A later job on the same `--output` folder can add work: more `--seeds`, `--models`, `--zones`, `--sensors`, `--time-differences`, `--time-difference-normalisation` or `--train-fractions`. These are part of the unit key. Keep `--data`, `--outer-folds`, `--inner-folds`, `--cnn-backend`, `--cnn-epochs` and `--quick` unchanged when you resume. They change the results for the same unit keys.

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

The job allows 3 hours. It submits no new unit after 9900 seconds (`STOP_AFTER_SECONDS`) and lets the submitted units finish. The units without CNNs run first. Both phases share the deadline and the progress count. The clock starts at the start of the batch script (`JOB_START`, passed to `sweep.py` as `--started-at`), so the 9900 seconds include the loading of the data and the computation of the features. Without `--started-at`, the clock starts when the `sweep.py` process starts. A unit that a time limit or a failure kills leaves no file: an atomic rename writes each result file.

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
- `summary.md`: the best configurations, the comparisons 1 board against 2 against 3, microphone against IMU against both, and with against without time differences, and the learning curve. These tables use complete within-session configurations (all outer folds and seeds done). The summary tells how many configurations it left out. The rankings and the comparisons use the training fraction 1 only. The learning curve has one row for each zone grid, model and fraction: the best configuration, the mean over the configurations and the mean number of training taps. The rows of one zone grid and model use the same configurations, those that are complete at every fraction. The cross-session table shows the best and mean accuracy of complete configurations for each direction, zone grid and model. When the input folders also contain within-session results, it compares both accuracies over the matching configurations.

To merge folders from several runs, give all of them: `summarise_sweep.py results/run1 results/run2 --output results/all`.

The double-tap table in `summary.md` compares the single-tap and double-tap accuracy on the same taps. It shows each zone grid and model with eligible pairs, with separate rows for each training fraction and held-out session or condition. Each configuration must be complete. Its accuracy counts all its scored pairs across folds and seeds. The table gives equal weight to each configuration in a row.

The held-out condition table reports the best and mean accuracy of complete configurations by test condition, zone grid and model. When the input also contains outer-fold results, it compares accuracy for the matching configurations. The outer folds pool the selected conditions. The summary shows unit counts and incomplete configuration counts across all evaluation modes.

## Time estimate

`--list` prints the number of units and an estimate. The PyTorch estimate comes from `SECONDS_PER_FIT` in `src/touchwood/sweep.py`. The Keras estimate uses `KERAS_SECONDS_PER_FIT`. Both use the fit count from the requested CNN grid. After a first job, `--list` also prints the measured mean unit time for each model.

### PyTorch fit estimates

Laptop measurements used one thread, the 4 x 2 grid, width 1, learning rate 0.003 and the two recorded sessions filtered to `knuckle` with `finger=knuckle`. Each fit used one outer training fold of approximately 1328 taps. The four-board microphone fits took 11.7 s over three epochs for `cnn`, 13.6 s for `cnn_aug` and 10.8 s for `cnn_hybrid_points`. For `cnn_hybrid_aug` with four boards, both sensors and time differences, the two fits after worker warm-up averaged 87.4 s over eight epochs. The `cnn_hybrid` estimate uses the `cnn` measurement because it adds prepared features only to the head. The hybrid point fit supplies both point estimates.

The estimate divides training time by the epoch count and by the sensor cost. Each board adds 1 for the microphone and 0.5 for the IMU. The estimate uses up to 40 epochs, the duration of one local hybrid parity fit. A smaller `--cnn-epochs` decreases the estimate. It uses a fixed allowance of 0.5 s per fit. Actual time also depends on the number of taps, CNN width and when training stops. The estimates for training fractions below 1 use the Keras measurement described below. They can overestimate PyTorch time because PyTorch does not trace a graph for each fit.

Cluster job 3453466 ran `scripts/cnn_parity.py` on four configurations, with three seeds and five folds. It used 120 worker slots on one node. The mean fit time per configuration ranged from 70 to 97 s for PyTorch and from 71 to 123 s for Keras. The laptop estimates do not predict cluster throughput.

### Earlier Keras sweep measurements

The following laptop measurements used one thread, 256 synthetic taps, a 4 x 2 grid, five outer folds and three inner folds.

| Model | Seconds per unit |
|---|---|
| `knn` | 0.1 |
| `rf` | 2 to 4 |
| `logreg` | 0.1 to 0.2 |
| `linsvm` | 0.1 to 0.4 |
| `cnn` | 62 (1 board, microphone), 149 (3 boards, microphone), 183 (3 boards, both sensors, time differences) |
| `cnn_aug` | 97 (1 board, microphone), 216 (3 boards, microphone), 250 (3 boards, both sensors, time differences) |
| `cnn_hybrid` | 65 (1 board, microphone), 123 (3 boards, microphone), 196 (3 boards, both sensors, time differences) |
| `riemann` | 0.2 to 0.3 |

In these Keras measurements, a CNN unit with the training fraction 0.25 took about three quarters of the time of the fraction 1. Graph tracing took the same time and early stopping took more epochs.

### Work estimates by backend

These `--list` estimates use all subsets of three boards, all sensors and time difference settings, and three seeds. Each time column gives total thread time and then elapsed time at 384 workers. The last row assumes that the same unit keys as in the first sweep already have results from the selected backend.

| Work | Configurations | Units to run | `--cnn-backend keras` | `--cnn-backend torch` |
|---|---:|---:|---:|---:|
| Default models, grid 4 x 2 | 264 | 3960 | 46 h / 7 min | 424 h / 66 min |
| Default models, grids 4 x 2, 8 x 4 and 16 x 8 | 693 | 8910 | 93 h / 15 min | 848 h / 133 min |
| The learning-curve command below | 1485 | 22275 | 295 h / 46 min | 2683 h / 419 min |
| The learning-curve command with earlier results | 1485 | 18315 | 229 h / 36 min | 2103 h / 329 min |

In the first Keras sweep (6732 units of `knn`, `rf`, `logreg`, `linsvm`, `cnn` and `cnn_aug`), the units took 185 hours on the cluster, 2.8 times the estimate of 67 hours. For the CNN models the factor was 2 to 4. With the measured times of that sweep, expect about 1.8 hours on 384 workers for the learning-curve command in the folder of the first sweep, and about 2.3 hours in an empty folder. These two values are extrapolations: `cnn_hybrid`, `riemann` and the smaller fractions did not run on the cluster yet. The longest CNN unit in that sweep took about 10 minutes. `--list` prints the measured mean time of each model that has results in `--output`.

The learning-curve command:

```sh
sbatch cluster/sweep.slurm --data data/raw --output ~/sweep/run1 --zones 4x2,8x4 --cnn-backend keras \
    --models rf,logreg,cnn,cnn_aug,cnn_hybrid,riemann --train-fractions 0.25,0.5,0.75,1.0
```

It leaves out 99 CNN configurations: the grid 8 x 4 with the fraction 0.25 (see "Learning curve"). Without `cnn_aug` at the fractions below 1, the work in the folder of the first sweep drops to about 1.3 hours on the cluster. To get this, run `cnn_aug` with the fraction 1 only, and the other models with all fractions, in two jobs.

The earlier Keras run with `--quick` had 240 units (3 boards, no IMU-only configuration, 3 outer folds, 1 seed). The estimate was about 41 minutes on one thread. It was too low for the CNN fits. The measured mean time per unit was 73 s for `cnn` and 81 s for `cnn_aug` (30 epochs at most), against estimates of 23 s and 34 s. The other measured means are 0.1 s (`knn`), 2.0 s (`rf`), 0.2 s (`logreg`) and 0.15 s (`linsvm`).

## Memory

Workers import the selected training library when they run a CNN unit. Input preparation also runs without either training library. The following laptop measurements used the earlier Keras path and a synthetic dataset of 5 MB.

| Worker | Resident memory |
|---|---|
| A scikit-learn worker | 172 MB |
| Peak for a Keras worker (3 boards, both sensors, time differences) | 1266 MB |

Keras and TensorFlow keep about 850 MB in a worker process after each CNN unit. `keras.backend.clear_session()` does not free it. On the laptop with the first session, a worker used 1.7 GB after one CNN unit and 6.0 GB after six. Job 3416440 ran out of memory after 15 minutes for this reason.

On the laptop, one PyTorch worker started at 214 MiB of resident memory. After three successive `ABCD-both-time-4x2-cnn_hybrid_aug` units it used 587, 563 and 561 MiB. The units used the two recorded sessions filtered to knuckle taps, one width-1 fit per unit and eight epochs per fit. Resident memory levelled off in this run. The default still replaces workers because this measurement covers one configuration and no inner fits.

The sweep runs units without CNNs first and reuses their workers. It then starts a separate pool for the CNN units. By default, the pool replaces each CNN worker after one unit. With `--workers 1`, CNN units run in spawned processes when worker replacement is enabled. Use `--units-per-worker` to change the limit or set it to 0 to keep workers for the full CNN phase. A new process costs about 2 seconds to start, while a CNN unit takes several minutes. With 192 Keras workers and the default limit, the first session used about 350 GB per node. Each worker also holds a copy of the dataset. The job asks for `--mem-per-cpu=3500M`, so 672 GB per node, below the 740 GB of a node. Check the peak with `sacct -j <jobid> --format=JobID,MaxRSS,ReqMem` after a job.

## Session-transfer experiment

`scripts/session_transfer.py` is an experiment, not a part of the sweep. It trains `rf`, `logreg` and the PyTorch `cnn` on one domain and tests them on another domain, with methods that try to reduce the domain shift. A domain is a recording session, or a group of passes of session 2. The configuration is: microphone and IMU, time differences, 4 x 2 zones, knuckle taps (`finger=knuckle` for session 1). `--boards` selects one or more board sets (default `ABC`). `rf` and `logreg` use the handcrafted features. `cnn` uses the inputs of the sweep: the waveform windows and the microphone log-energy of each board, and the time differences. The script uses the pipelines, the CNN trainer, the hyperparameter grids of `rf` and `logreg`, the inner folds and the outer folds of the sweep. `cnn` needs the PyTorch extra. It has one width and one learning rate (`--cnn-width`, default 1, and `--cnn-learning-rate`, default 0.01).

Directions:

- `session2_to_session1` and `session1_to_session2`;
- `early_to_late` and `late_to_early`, inside session 2: passes 1-3 against passes 4-7. Board B was pressed again between pass 3 and pass 4. Pass 2 used a screwdriver handle, so the knuckle filter removes it. The guided takes (`p*`) start after pass 3, so they join passes 4-7. The time of the new press of board B is not recorded, so the guided takes can be on either side of it. `--exclude-guided` leaves them out.

A direction needs taps in both domains. Session 1 has no board D, so a board set with D has only the directions inside session 2.

Time differences (`--time-difference-normalisation`, default `none`): the option sets the time columns of all models, as in the sweep (`sweep.py --time-difference-normalisation`).

- `none`: the raw differences in milliseconds, `len(boards) - 1` columns;
- `per-tap`: the arrival times of each tap standardised across its boards, `len(boards)` columns, because the zero of the first board is part of the vector. These columns replace the raw differences;
- `both`: the raw differences, then the per-tap columns.

The value is a property of the inputs. Use one `--output` folder for each value. The script writes the value to `setup.json` and the report, and stops if `--output` holds units of a run with another value. A `setup.json` without the value comes from a run with `none`. Compare the values with `standardise` to see what the per-tap normalisation adds to the standardisation per domain. With `per-tap`, the methods `time_offset` and `time_offset_level` have no raw difference to centre: the default `--transforms` leaves them out, and the script refuses them if you select them. With `both`, they centre the raw columns only. All other methods work on all time columns.

Methods (`--transforms`), each with and without few-shot calibration:

| Method | Change to the model inputs | Models |
|---|---|---|
| `none` | no change. `cnn` takes the scales of the source domain, as in the sweep | all |
| `without_time` | no time differences | `rf`, `logreg` |
| `time_offset` | each time difference minus its median in its domain: removes a constant clock offset for each board | `rf`, `logreg` |
| `standardise` | each feature or scalar input standardised with the mean and standard deviation of its domain. For `cnn`, see below | all |
| `level` | each level feature minus its median in its domain. The level features are the log10 peak and log10 RMS of the microphone and of the 3 accelerometer axes of each board. This removes a coupling gain for each board and sensor | `rf`, `logreg` |
| `time_offset_level` | `time_offset`, then `level` | `rf`, `logreg` |

For `cnn`, `standardise` standardises the log-energies and the time differences of each domain. It subtracts the mean of each board and IMU axis in the domain and divides by the RMS of the centred samples. It does not change the microphone windows: each window is already divided by its own peak, and the log-energy carries the level. A device can compute these statistics from a count, a sum and a sum of squares for each value.

The domain statistics use all taps of the domain and no label. The test taps of the target domain contribute to its statistics (transductive setting).

The causal statistics use no later tap. The units of `standardise` also score the source model with target statistics from the first N taps of an order of the target taps (`--causal-taps`, default 8, 16, 32, 64 and `all`). The accuracy uses only the later taps. With `all`, each tap uses all taps before it, and the accuracy uses the taps after the first 8. There are two orders:

- `recording`: the order of the takes. A pass of the recordings visits the points in row-major order, so the first taps come from one part of the table;
- `random`: one permutation for each direction and draw. It shows the effect of first taps that spread over the table.

Every transfer unit records its own accuracy on the same later taps, so the report compares `none`, the transductive statistics and the causal statistics on equal test taps.

Online adaptation (`--online`) updates the target statistics from the taps that the model classifies with high confidence. The device starts from the statistics of the first N taps of an order (`--online-taps`, default 8 and 16). It classifies each later tap with the statistics of the taps that it added before. The methods differ in the later taps that they add:

- `initial`: none;
- `running`: every tap, as `all` of the causal statistics;
- `confident`: a tap only if its highest class probability is more than a threshold (`--online-thresholds`, default 0.3, 0.5, 0.7 and 0.9, each more than 0 and less than 1);
- `confident_weighted`: as `confident`, with the highest class probability as the weight of the update. It also has the threshold 0, which adds every tap with its weight. The initial taps have the weight 1, so a later tap counts less than an initial tap.

The statistics are a count, a mean and a sum of squared deviations (M2) for each channel, updated with the Welford method. A device keeps these three numbers and no earlier tap. A channel is a feature of `rf` and `logreg`. For `cnn`, a channel is an IMU axis, a log-energy or a time difference. The decision uses the probabilities of one tap, also for a double tap. No label of the target domain is used.

The units of `standardise` also hold these results. The report compares them with the transductive result on the same test taps, the taps after the first N. It gives the percentage of these taps that update the statistics. The file `online.csv` has one row for each unit, order, N, method and threshold. For example:

```sh
sbatch cluster/session_transfer.slurm --boards ABC,ABCD --models rf,cnn --transforms standardise --online \
    --causal-taps 8,16 --shots 1 --weights 10 --reference-seeds 0 --output ~/session-transfer/run3
```

Without adaptation and with the draws 0, 1 and 2, a cross-session unit of `rf` gives the same accuracy and hyperparameters as the unit of `sweep.py --test-session` for the configuration `ABC-both-time-4x2-rf` and the same seed. A laptop check with the full grids measured this on the two sessions: 66.9 % for session 2 to session 1 and 49.4 % for session 1 to session 2 (mean of the 3 seeds). For `cnn`, a test on synthetic data checks that the unit and the sweep give the same scores.

Each unit of work is one board set, direction, method, model and draw. For `rf` and `logreg`, the inner folds choose the hyperparameters on the source domain only, grouped by tap point. For `cnn`, a part of the source domain, grouped by tap point, stops the training early. The draw sets the model seed (draws 0, 1 and 2 use the seeds 0, 1 and 2 of the sweep) and the calibration taps. A unit scores the model on the whole target domain, then calibrates it with k labelled taps per zone of the target domain (`--shots`, default 1, 2, 4 and 8):

- `weight w`: the taps join the training taps with the weight w (`--weights`, default 1 and 10). `cnn` repeats each calibration tap w times, so its weights must be integers;
- `head` (`cnn` only): the head of the source model trains on the calibration taps for 50 epochs, with a learning rate of 0.001. The encoders do not change.

In each zone, the calibration taps come from k different tap points. The test taps are the target taps of all other points, so no tap of a calibration point is a test tap. Each calibrated result also records the accuracy of the uncalibrated model on the same test taps. For one direction, draw and k, every method and model gets the same calibration taps. The causal results have no calibration.

The in-session reference is the cross-validation of the sweep on the target domain alone: outer folds grouped by tap point, 3 seeds (`--reference-seeds`). It tests on points that its training taps do not contain. A transfer tests on the points of the source domain, in another session or pass, so a transfer can score above the reference.

The report gives single-tap and double-tap accuracy (pairs by session, take and `tap_pair`, mean of the class probabilities), as the mean and standard deviation over the draws (default 10). It gives both values for all taps and for the taps outside a dead band: the tap points more than 10 cm from each internal border of the 4 x 2 grid. Files in `--output`:

- `report.md`;
- `transfer.csv`, `later.csv`, `causal.csv`, `few_shot.csv` and `reference.csv`;
- `few_shot_<boards>.png`: single-tap accuracy against k, at the largest weight;
- `setup.json`: the options of the run;
- `taps-<boards>.json`: the point, zone, take and band flag of each row;
- `units/`: one JSON file per unit. Each file holds the rows and the class probabilities of each scored tap, with 4 decimals.

Run the same command again to continue after a stop. `--report-only` writes the report again from the unit files. The script stops if `--output` holds units of a run with other options.

Laptop check (not a result):

```sh
uv run --extra cpu python scripts/session_transfer.py --data data/raw --quick --workers 4 \
    --output ~/.cache/touchwood-scratch/session-transfer/quick
```

`--quick` uses the quick grids of the sweep, 2 inner folds, 3 outer folds, 2 draws, k = 1 and 4, w = 10, 1 reference seed and at most 30 epochs for `cnn`.

Full run on the cluster, one node:

```sh
cd ~/touchwood/host
sbatch cluster/session_transfer.slurm --boards ABC,ABCD --models rf,cnn \
    --output ~/session-transfer/run2
```

From another clone, set its path: `sbatch --export=ALL,TOUCHWOOD_ROOT=<clone> cluster/session_transfer.slurm ...`. Without this option, the job runs the clone `~/touchwood`.

The command with `--boards ABC,ABCD --models rf,cnn` makes 660 units. On 2026-12-10 (job 3464956), they took 30 hours on one thread and 23 minutes on 192 workers, with the data load and the report. The longest unit, a `cnn` unit with 9 fits, took 19 minutes. The peak resident memory of the job was 91 GiB. The output folder was 262 MiB.

## Compression experiment

`cluster/compression.slurm` trains, exports and reports the variants of `scripts/compression.py` in one job (see [`host/README.md`](../README.md#compression-experiment)). It needs session 2 in `data/raw` and the environment of `firmware-export/`. Its limit of 3 hours is the maximum of the partition `ar_fin`.

```sh
cd ~/touchwood/host
~/.local/bin/uv sync --project firmware-export --group export
sbatch cluster/compression.slurm ~/compression/run1
```

## Limitations

- The IMU windows must have 100 samples for the CNN. The loader gives the length. The CNN crops or pads other lengths. The handcrafted features assume the nominal rate of 952 Hz (`IMU_RATE_HZ` in `src/touchwood/features.py`).
- A tap without a shared time (NaN in `t_<board>`) gets the median time difference of the training taps for the handcrafted models and `riemann`, and zero (the mean) for the CNN models.
- Keras builds and traces a new model for each fit. This costs about 2 seconds per fit.
- The CNN trains with batches of 16 taps, at most 100 epochs (`--cnn-epochs`), and stops after 15 epochs without improvement on a validation set. The validation set is one fold of six of the training taps (about 17 percent), grouped by tap point and stratified by zone. If a zone has fewer than 6 taps in the training set, the number of folds is smaller and the validation set is larger. The training raises an error if even 2 folds are impossible. With batches of 32 and a patience of 10, the CNN stayed at chance level on 200 taps.
- See "Cross-validation" for the limits of the grid 16 x 8, and "Learning curve" for the limits of the small training fractions.
