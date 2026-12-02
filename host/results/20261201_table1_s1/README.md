# Results of session 20261201_table1_s1

Tap localisation results on the first recording session, from the model sweep of 2 December 2026. The sweep ran on the CRIANN cluster, and the last fast units ran on a laptop. The method is in [`host/cluster/README.md`](../../cluster/README.md).

| File | Content |
|---|---|
| `README.md` | This file: the setup, the main results and what they mean |
| `summary.md` | All tables that `scripts/summarise_sweep.py` writes: best configurations, comparisons, learning curve |
| `configurations.csv` | One row for each of the 1749 configurations: mean and standard deviation of the accuracy |
| `learning_curve.csv` | The learning-curve table |
| `learning_curve.png`, `learning_curve.svg` | The learning-curve figure (best configuration of each model) |

The 25047 result files (one for each unit) are on the cluster in `~/sweep/run1` (185 MB). They are not in the repository.

## Data

- One table of 160 x 80 cm, 128 tap points: the centres of 10 cm squares on a 16 x 8 grid.
- 2 finger taps for each point, so 256 taps. The taps were recorded in one continuous take for each board and labelled offline with `scripts/label_sequence.py`.
- 3 boards (Arduino Nano 33 BLE Sense Rev1) under the table at A (30, 70), B (140, 60) and C (50, 10). Each board records its microphone (16 kHz) and its IMU (accelerometer and gyroscope, 952 Hz). IMU means inertial measurement unit.
- No USB start-of-frame synchronisation: the session was recorded before it existed. The time differences between the boards use the host arrival time (see "Limitations").

## Method

- A **configuration** is a subset of the boards (7 subsets), the sensors (microphone, IMU or both), the time differences between the boards (with or without, for 2 boards or more), a zone grid and a model. One zone grid and model has 33 configurations.
- **Zone grids**: the points merge into 4 x 2 zones (40 cm squares, 8 classes, chance level 12.5 %), 8 x 4 zones (20 cm squares, 32 classes, chance level 3.1 %) or 16 x 8 zones (one point for each zone).
- **Nested cross-validation**: 5 outer folds and 3 seeds give the accuracy. 3 inner folds inside each outer training part choose the hyperparameters. All folds group the taps by point, so the two taps of a square are never on both sides of a split: the test measures the localisation of a tap on a square that the model has never seen. The folds are stratified by zone.
- **Accuracy**: the share of test taps in the correct zone, mean over the 15 units (5 folds x 3 seeds) of a configuration. "Best" is the best of the 33 configurations of a model.

### Models

| Model | Inputs | Classifier |
|---|---|---|
| `rf` | handcrafted features of each window, time differences | random forest |
| `logreg` | as `rf` | logistic regression |
| `linsvm` | as `rf` | linear support vector machine |
| `knn` | as `rf` | k nearest neighbours |
| `riemann` | covariance matrices of the windows of each board, in the tangent space, time differences | logistic regression |
| `cnn` | raw signal windows, time differences | the small convolutional neural network (CNN) of the project |
| `cnn_aug` | as `cnn`, with augmentation of the training taps (onset shift, gain, noise, time jitter) | as `cnn` |
| `cnn_hybrid` | as `cnn`, plus the handcrafted features as one more input of the head | as `cnn` |

## Main results

Best configuration of each model with all the training data (about 205 training taps for each outer fold):

| Model | 4 x 2 zones | 8 x 4 zones |
|---|---|---|
| `rf` | **85.5 %** | 59.7 % |
| `linsvm` | 84.6 % | 54.2 % |
| `logreg` | 83.3 % | **60.4 %** |
| `riemann` | 79.5 % | 50.6 % |
| `cnn_hybrid` | 75.1 % | 44.6 % |
| `knn` | 63.5 % | 36.2 % |
| `cnn_aug` | 63.0 % | 21.3 % |
| `cnn` | 58.7 % | 19.6 % |

The standard deviation over the 15 units of one configuration is 4 to 8 points. A difference of 1 or 2 points between two models is not significant.

The best configurations:

- 4 x 2 zones: `rf`, boards ABC, both sensors, with time differences: 85.5 % (standard deviation 5.1 points).
- 8 x 4 zones: `logreg`, boards ABC, IMU only, with time differences: 60.4 % (standard deviation 8.0 points).

### What helps

- **More boards.** 3 boards are better than 2, and 2 are much better than 1. Example, `rf` at 4 x 2: 60.7 % with the best single board, 84.3 % with the best pair, 85.5 % with the three boards.
- **Time differences between the boards.** Paired comparison at 4 x 2 and 8 x 4, same board subset, sensors and model: the time differences improve 12 of 12 pairs for `rf`, by 13.7 points on average at 4 x 2 and 10.2 points at 8 x 4. The other models gain 1.5 to 15.6 points on average, and improve 10 to 12 of their 12 pairs.
- **The IMU.** At 4 x 2 and 8 x 4, the IMU alone is better than the microphone alone for every model except `cnn` and `cnn_aug`. At 8 x 4, the IMU alone is better than both sensors together for `logreg` and `rf`.

### The CNN models

- The plain CNN overfits: in a separate diagnostic run (not in this folder), it reached 100 % on its training taps and 30 to 60 % on the test taps. With about 205 training taps, the data limits it, not the architecture.
- Augmentation (`cnn_aug`) gives a mean paired difference of +2.9 points at 4 x 2 (25 wins of 33 pairs) and +0.0 points at 8 x 4 (13 wins of 33). Best against best, it gives +4.3 and +1.7 points. It does not solve the lack of data.
- The hybrid head (`cnn_hybrid`) is the best CNN. Best against best, it gives +16.4 points over `cnn` at 4 x 2 and +25.0 points at 8 x 4. The mean over the 33 configurations gives +25.1 and +25.2 points. It is still 10.4 points below `rf` at 4 x 2.

### The Riemannian model

`riemann` stays 2 to 10 points below `logreg` at every training size (2 to 4 points at 4 x 2, 5 to 10 points at 8 x 4). On this data, the covariance matrices of the windows do not do better than the handcrafted features. No covariance crosses two boards, because the boards are not synchronised to the sample.

## Learning curve

![Learning curve](learning_curve.png)

Each unit trains on 25, 50, 75 or 100 % of the tap points of its outer training part. The test folds do not change. Best configuration accuracy (%):

| Model | 4 x 2, 52 taps | 103 taps | 153 taps | 205 taps | 8 x 4, 64 taps | 103 taps | 153 taps | 205 taps |
|---|---|---|---|---|---|---|---|---|
| `rf` | 62.6 | 80.5 | 83.5 | 85.5 | 31.8 | 36.9 | 47.4 | 59.7 |
| `logreg` | 60.3 | 74.3 | 80.3 | 83.3 | 36.8 | 41.5 | 53.2 | 60.4 |
| `riemann` | 57.6 | 72.5 | 76.3 | 79.5 | 31.9 | 35.6 | 45.1 | 50.6 |
| `cnn_hybrid` | 41.4 | 62.3 | 69.3 | 75.1 | - | 30.8 | 37.0 | 44.6 |
| `cnn_aug` | 24.0 | 53.6 | 60.2 | 63.0 | - | 5.7 | 9.5 | 21.3 |
| `cnn` | 29.7 | 42.7 | 51.7 | 58.7 | - | 5.6 | 10.3 | 19.6 |

At 8 x 4 with 25 %, each zone keeps one point (64 taps). The CNN models cannot run there: their validation set needs a second point in each zone. For the other models, the inner folds at this point group by tap, not by point, so the choice of the hyperparameters is weaker. The outer test folds do not change, so the accuracy stays a fair measure.

What the curve shows:

- **At 4 x 2, the classical models level off and the CNN models do not.** From 153 to 205 taps, `rf` gains 2.0 points and `logreg` 3.0 points, but `cnn_hybrid` gains 5.8 points and `cnn` 7.0 points.
- **The gap between `rf` and `cnn_hybrid` at 4 x 2 gets smaller**: 21.2, 18.2, 14.2, then 10.4 points. The gap shrinks by about 4 points for each 50 more taps. A straight-line extrapolation closes it at about 340 training taps, 1.7 times the current data. The gains usually slow down as the data grows, so 2 to 3 times the current data is a more careful guess. This is an extrapolation from 4 points: use it as an order of magnitude only.
- **At 8 x 4, every model still climbs fast**: `rf` and `logreg` gain 7 to 12 points for each 50 more taps. More data helps every model at this grid, not only the CNN.
- The plain CNN at 8 x 4 stays below 22 %. It is not worth more work. The hybrid head is the CNN to keep.

## Limitations

- **One session only.** The training and test taps come from the same day, the same table and the same board positions. The results do not show how a model behaves on a new session.
- **Two taps for each point.** The training set is small: about 205 taps for 8 or 32 classes.
- **Best of 33 configurations.** The "best" values come from the same outer folds that rank the configurations, so they are a little optimistic. The mean over the 33 configurations gives the same groups at 4 x 2 and 8 x 4: `logreg`, `linsvm`, `rf` and `riemann` first (in this order), then `cnn_hybrid`, then `knn`, then the plain CNN models. On this mean, `logreg` is ahead of `rf` at both grids (69.1 % against 65.9 % at 4 x 2).
- **The units are not independent.** The folds of one seed share their training taps. The standard deviation describes the variation, it is not a confidence interval.
- **Time differences without synchronisation.** The fit of the host arrival time drifts by up to 0.7 ms (audio) and 1.4 ms (IMU) over the take. The standard deviation of the time differences between two boards is only 1.1 ms (audio) and 0.6 ms (IMU), so for the IMU the drift is larger than the signal, and for the audio it is more than half of it. The time differences still help every model. A session with the USB start-of-frame synchronisation should make them more accurate.
- **The 16 x 8 grid does not measure localisation.** Each zone is one point, so the folds group by tap and each test tap has its twin in the training set. Its results (best 45.8 %, `linsvm`) measure the recognition of a seen square. Do not compare them with the other grids.

## Consequences for the next session

- Record about 2.5 times more data: 5 taps for each point instead of 2, 640 taps (about 512 training taps for each outer fold). This shows whether `cnn_hybrid` reaches `rf` at 4 x 2, and it should raise every model at 8 x 4.
- Turn on the USB start-of-frame synchronisation, for more accurate time differences.
- Keep the same board positions, so a model trained on one session can be tested on the other (cross-session test).
- Tap the points in a random order and record noise takes.

## Reproduce

```sh
cd host
rsync -a <user>@arctic.criann.fr:sweep/run1/ ~/sweep-run1/   # the result files of the cluster
# Merge them into summary.md, configurations.csv and learning_curve.csv (units.csv is not kept here)
uv run python scripts/summarise_sweep.py ~/sweep-run1 --output results/20261201_table1_s1
rm results/20261201_table1_s1/units.csv
# Draw the learning curve; --statistic mean for the mean over the configurations
uv run python scripts/plot_learning_curve.py results/20261201_table1_s1/learning_curve.csv \
    --title "Learning curve, session 20261201_table1_s1"
```

The sweep commands are in [`host/cluster/README.md`](../../cluster/README.md). The code was at commit `ac4aaa3`.
