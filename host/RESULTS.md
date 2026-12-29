# Results

This file records the measured results of the tap-localisation experiments, with the setup of each measurement. The commands and the options are in `cluster/README.md`. The recording procedure is in `DATASET.md`.

All accuracies are percentages. "Single" is the accuracy of one tap. "Double" is the accuracy of a pair of taps on the same point, about 0.3 s apart, fused by the mean of the class probabilities (see "Double tap"). Unless a section says otherwise:

- The data is session 1 (`20261201_table1_s1`, boards A, B and C) and session 2 (`20261208_table1_s2`, boards A, B, C and D), knuckle taps only (`--conditions knuckle --condition-alias finger=knuckle`).
- The cross-validation has 5 outer folds and 3 seeds, grouped by tap point: a test point is never in the training part. The inner folds choose the hyperparameters.
- "Mean of N" is the mean over N configurations. "Best" is the configuration with the highest accuracy on the test data, so it is optimistic.

## Zone grids

The tap points are the centres of the 10 cm squares of the 160 x 80 cm table, a grid of 16 x 8 points.

| Grid | Zone size | Zones | Chance level |
|---|---|---|---|
| 4 x 2 | 40 x 40 cm | 8 | 12.5 % |
| 8 x 4 | 20 x 20 cm | 32 | 3.1 % |

The target of the project is the 4 x 2 grid with double taps.

The sweep also has a 16 x 8 grid (one zone for each 10 cm square). On this grid the folds group by tap, so the training part contains other taps of the test point. It measures the recognition of a known point and cannot be compared with the other grids. Its best result is 94.1 % (linsvm, ABCD, microphone).

## Models

| Name | Model |
|---|---|
| `rf` | Random forest on the handcrafted features |
| `logreg` | Logistic regression on the handcrafted features |
| `linsvm` | Linear support vector machine on the handcrafted features |
| `knn` | k-nearest neighbours on the handcrafted features |
| `riemann` | Logistic regression on the covariance matrices of the signals, mapped to their tangent space |
| `cnn` | Small convolutional network (CNN) on the signals, one shared encoder for each sensor type |
| `cnn_hybrid` | The CNN with the handcrafted features added before its last layers |

The handcrafted features are the band energies, the spectral shape, the envelope and the level of the microphone signal, the levels of the IMU axes, and the time differences between the boards. The time differences are the delays between the tap onsets of two boards.

## Board count and zone grid

Sweep `run2`: all subsets of the boards, sensors `both`, `microphone` and `imu`, with and without time differences, all models. The CNN of this run is the Keras version. The table gives the best configuration for each number of boards (optimistic, see above).

| Boards | 4 x 2, best single (double) | 4 x 2, best rf | 8 x 4, best single (double) | 8 x 4, best rf |
|---|---|---|---|---|
| 1 | 72.8 (77.3), B, cnn_hybrid | 60.0 / 67.8, A | 47.5 (53.9), A, logreg | 38.5 / 45.1, A |
| 2 | 80.1 (82.4), AB, cnn_hybrid | 77.5 / 82.1, AB | 55.8 (62.4), AC, logreg, IMU only | 54.7 / 59.3, AB |
| 3 | 82.3 (87.0), ABC, rf | 82.3 / 87.0, ABC | 60.1 (66.3), ABD, rf | 60.1 / 66.3, ABD |
| 4 | 83.6 (88.0), ABCD, rf | 83.6 / 88.0, ABCD | 61.2 (68.1), ABCD, rf | 61.2 / 68.1, ABCD |

- A fourth board adds about 1 point at 4 x 2. Three boards (ABC or ABD) are sufficient.
- One board cannot use time differences. It must find the position from the shape of the signals only.

### Sensors and time differences

Best accuracy for each sensor set, all board subsets, `run2`:

| Model | 4 x 2, microphone | 4 x 2, IMU | 4 x 2, both | 8 x 4, microphone | 8 x 4, IMU | 8 x 4, both |
|---|---|---|---|---|---|---|
| rf | 81.6 | 83.0 | 83.6 | 53.6 | 59.8 | 61.2 |
| logreg | 78.2 | 82.5 | 80.7 | 52.1 | 59.0 | 58.8 |
| cnn_hybrid (Keras) | 81.2 | 77.6 | 80.1 | 52.5 | 51.8 | 56.4 |

IMU means inertial measurement unit (accelerometer and gyroscope). The microphone and the IMU give similar results. Both together are best for rf.

The time differences, paired (the same boards, sensors, model and grid, with and without time differences, 33 pairs):

| Model | 4 x 2, mean gain | 8 x 4, mean gain | Pairs with a gain |
|---|---|---|---|
| rf | +12.5 | +12.5 | 33 of 33 at both grids |
| cnn (Keras) | +8.8 | +4.9 | 29 and 25 of 33 |
| logreg | +4.3 | +2.3 | 33 of 33 |
| cnn_hybrid (Keras) | +2.2 | +1.5 | 25 and 24 of 33 |

### Held-out session and held-out condition

Train on one session, test on the other session (no adaptation, `run2-test-s1` and `run2-test-s2`; the CNN was not in these runs). The best configurations:

| Test session | 4 x 2, best single (double) | 8 x 4, best single (double) |
|---|---|---|
| Session 1 (train on session 2) | 66.9 (67.7), rf, ABC, both | 33.6 (37.0), rf, ABC, IMU |
| Session 2 (train on session 1) | 55.4 (61.0), rf, ABC, microphone | 24.9 (28.6), rf, ABC, microphone |

See "Session transfer" for the methods that decrease this loss.

Train on knuckle taps, test on taps with a screwdriver handle (`run2-condition`): 81.4 % at 4 x 2 and 72.1 % at 8 x 4 (rf, microphone). The test points of this run are also in the training part (with knuckle taps), so the values are higher than those of the cross-validation by point. A different tap object does not prevent the localisation.

### Learning curve

Session 1 only (256 taps, 3 boards): see `results/20261201_table1_s1/README.md`. At 4 x 2, the best rf goes from 62.6 % with 52 training taps to 85.5 % with 205 training taps. The gain decreases at each step (+17.9, +3.0 and +2.0 points), so the curve flattens. Session 2 adds more taps for each point. The learning curve was not measured on the two sessions together.

## CNN

### PyTorch and Keras

The CNN was first written with Keras, then rewritten with PyTorch (`touchwood.torch_cnn`). The PyTorch version is the default of the sweep (`--cnn-backend torch`).

Parity check (4 configurations x 3 seeds x 5 folds, the same folds for both): the mean difference is -0.7 points. `cnn_hybrid` at 4 x 2 is 2.8 +/- 0.9 points lower with PyTorch. The cause is not known.

Sweep `run3-torch-wide` (4 x 2, boards ABCD, ABC and ABD, sensors `both` and `microphone`, with time differences, widths 1, 1.5 and 2, learning rates 0.003 and 0.01), compared with the Keras CNN of `run2` on the same folds:

| Model | PyTorch, mean of 6 | Keras, mean of 6 | Difference | Better in |
|---|---|---|---|---|
| cnn | 82.3 | 79.5 | +2.8 +/- 0.5 | 6 of 6 configurations |
| cnn_hybrid | 80.2 | 79.7 | +0.5 +/- 0.5 | 4 of 6 configurations |

The best PyTorch CNN is ABCD, microphone only: 82.9 single, 84.8 double.

The hybrid CNN helped when the dataset was small (session 1 only). With the two sessions and the PyTorch trainer, `cnn` is 2 points better, so `cnn_hybrid` and its variants are no longer in the default model list of the sweep. In the parity check at 4 x 2, the PyTorch `cnn_hybrid` is also 2.8 points lower than the Keras one. This cause is not investigated further.

### Width

Speed on the cluster: the PyTorch fits are 1.1 to 1.6 times faster than the Keras fits (mean for each configuration of the parity check).

Sweep `run4-torch-wider` (the same configurations, `cnn` only, widths 2, 3 and 4, learning rates 0.01 and 0.02): +0.2 +/- 0.6 points over widths 1 to 2. The inner folds chose widths 2, 3 and 4 about equally often, and the fits took 1.6 times longer. A width above 2 gives no gain.

Smaller widths with the dead band (sweeps `run8-width-0.5`, `run8-width-1` and `run8-width-1.5`): one fixed width each, learning rate 0.01, the options and folds of `run5-double-tap`. Difference to width 2, mean +/- standard error over the 6 configurations, with the number of configurations where the smaller width is better:

| Width | Single | Double | Band, single | Band, double | Band, double, 5 % rejected |
|---|---|---|---|---|---|
| 1.5 | -0.4 +/- 1.0 (3 of 6) | -0.1 +/- 1.0 (3 of 6) | -1.3 +/- 0.8 (2 of 6) | -1.0 +/- 0.5 (0 of 6) | -0.7 +/- 0.5 (1 of 6) |
| 1 | -0.6 +/- 0.7 (3 of 6) | -0.3 +/- 0.8 (3 of 6) | -0.4 +/- 0.5 (2 of 6) | -0.2 +/- 0.3 (2 of 6) | -0.1 +/- 0.2 (2 of 6) |
| 0.5 | -2.4 +/- 0.8 (0 of 6) | -1.6 +/- 0.9 (1 of 6) | -2.6 +/- 0.7 (0 of 6) | -1.4 +/- 0.6 (0 of 6) | -0.8 +/- 0.6 (1 of 6) |

Width 1 gives 98.3 % with the band and double taps (width 2: 98.6 %), and 99.5 % with 5 % rejected (width 2: 99.6 %). The differences are in the noise. The audio encoder at width 1 needs about 28 % of the operations of width 2: 0.75 million against 2.7 million multiply-accumulate operations for each board and tap (calculated from the layer sizes, with a window of 800 samples). In these 6 configurations, the accuracy difference is in the noise. With four boards, the operation count therefore decides: width 1 is the better choice. With two or three boards, the board subsets below show a loss of about 1 point for width 1. Width 1.5 is lower than width 1 in this run, so the differences between widths 1 and 2 are mostly noise. Width 0.5 loses 1.4 points with the band.

The sweeps `run10-width-1-lr-0.003` and `run10-width-1-lr-0.02` test width 1 with other learning rates, with the same options and folds. Difference to width 1 with learning rate 0.01: 0.003 gives -0.5 +/- 0.6 points with the band and double taps (-0.5 +/- 0.3 with 5 % rejected), and 0.02 gives -0.8 +/- 0.7 (-0.6 +/- 0.3). The learning rate 0.01 stays the best.

Width 1 on every board subset (sweep `run10-boards-width-1`: the options of `run6-boards`, 4 x 2 only, `cnn` width 1, learning rate 0.01). For each subset, the time option with the higher single-tap accuracy is kept, as in the board count section. Mean over the subsets of each size, width 1 with width 2 (`run6-boards`) in brackets:

| Boards | Band, double | Band, double, 5 % rejected |
|---|---|---|
| 1 | 88.9 (89.5) | 91.2 (91.3) |
| 2 | 94.6 (95.4) | 96.3 (97.1) |
| 3 | 97.1 (98.1) | 99.0 (99.4) |
| 4 | 99.4 (99.3) | 99.9 (99.9) |

Over the 15 subsets, width 1 is 0.7 points lower with the band and double taps, and 0.5 points lower with 5 % rejected. Width 2 is better in 10 of the 15 subsets. The difference of a single subset goes from -3.5 (BD) to +2.7 (CD) points, so one subset alone does not show a clear difference. With four boards, the two widths are equal. With two or three boards, width 2 can be better by about 1 point. These values come from other runs and a different selection of the time option than the table of the 6 configurations above, so the four-board values are not the same.

Three boards with 10 seeds (sweeps `run11-three-boards-width-1` and `run11-three-boards-width-2`: subsets ABC, ABD, ACD and BCD, both sensors, with time differences, learning rate 0.01, seeds 0 to 9, the same folds for both widths). Mean over the 4 subsets and 10 seeds:

| Width | Double | Band, single | Band, double | Band, double, 5 % rejected |
|---|---|---|---|---|
| 1 | 82.8 | 95.1 | 97.0 | 98.4 |
| 2 | 84.7 | 95.9 | 97.6 | 98.9 |

Width 1 minus width 2, paired by subset and seed (40 pairs): -1.9 +/- 0.5 points double, -0.7 +/- 0.3 with the band and double taps, -0.6 +/- 0.3 with 5 % rejected. For each of these three values, width 1 is better in 11 to 14 of the 40 pairs. The 40 pairs are not independent: the seeds share the same taps, and the subsets share boards. The standard errors are therefore optimistic. With three boards and the band, width 2 is better by 0.8 points with single taps and 0.7 points with double taps. Most of the loss comes from ABC and ACD. With the band and double taps, ABD and BCD differ by less than 0.2 points. The choice with three boards depends on the inference time on the board: the audio encoder at width 2 needs about 3.6 times the operations of width 1, for each board and tap.

### Size on the board

The int8 export of the PyTorch CNN (`scripts/export_torch_cnn.py`) uses only operators that the firmware runtime supports: `CONV_2D`, `DEPTHWISE_CONV_2D`, `AVERAGE_POOL_2D`, `RESHAPE`, `FULLY_CONNECTED` and `SOFTMAX`. The firmware must enable the features `op-depthwise-conv-2d` and `op-reshape`.

Measured on one fit with the nanoglia parity check (`scripts/nanoglia_parity.py`, see `README.md`): `ABCD-both-time-4x2-cnn`, width 2, seed 0, fold 0. The float fit is 75.1 % correct on its 337 test taps (cluster job 3456258). The parity check compares outputs, not accuracy. The arena values come from the portable C kernels of CMSIS-NN on the PC, not from the board.

| Part | `.tflite` size | Total arena (graph block and tensor arena) | Exact int8 outputs, nanoglia against the builtin kernels of LiteRT |
|---|---|---|---|
| `audio_encoder` | 36800 B | 30591 B | 100 % |
| `imu_encoder` | 8568 B | 5679 B | 100 % |
| `head` | 10048 B | 1295 B | 2695 of 2696, maximum difference 1 step |

- The three parts together are 55416 B of flash.
- The audio encoder at width 2 needs about 30 KB. The firmware runs width 1 and reserves 32 KB for the three parts.
- The reference is the LiteRT interpreter with its builtin kernels (`BUILTIN_WITHOUT_DEFAULT_DELEGATES`). By default, the LiteRT interpreter applies the XNNPACK delegate, which requantises with one rounding instead of two. Against XNNPACK, nanoglia differs by 1 step on 2.6 % of the audio encoder outputs and 1.6 % of the IMU encoder outputs.
- In the head, the second `FULLY_CONNECTED` differs by 1 step on 1 of 2696 values, near a rounding tie. No zone changes.
- The zone prediction of nanoglia agrees with the builtin kernels on 337 of 337 taps, and with XNNPACK on 336. Against the float model, nanoglia and the builtin kernels agree on 325 taps, XNNPACK on 324. The int8 quantisation changes the zone of 12 to 13 taps (about 4 %). The runtime difference changes 1 more tap at most. The board gives the exact outputs of the builtin kernels on the fixed inputs of the benchmark (see "Time on the board"). The accuracy on new taps on the board is not measured yet.

#### Accuracy of the int8 model

`--save-fits` keeps each CNN fit of the sweep. `scripts/export_sweep_fits.py` exports each fit to int8 LiteRT, with the fit taps of the same fold as calibration data, and scores it on the test taps of the fold. Run5 options, 6 configurations, 3 seeds, 5 folds (run9). The int8 models run on the builtin kernels of LiteRT. Mean of the 6 configurations, float / int8:

| Width | Single | Double | Band single | Band double | Band double, 5 % rejected |
|---|---|---|---|---|---|
| 1 | 81.8 / 81.8 | 84.3 / 84.1 | 96.6 / 96.4 | 98.3 / 98.2 | 99.5 / 99.4 |
| 2 | 82.4 / 82.3 | 84.6 / 84.5 | 97.0 / 96.8 | 98.6 / 98.4 | 99.6 / 99.4 |

The band columns use the dead band of 10 cm (see "Dead band between the zones"). The mean loss of the int8 model is 0.26 points or less. The largest loss of one configuration is 1.0 point (ABD-both, band single: 96.6 to 95.6 at width 1, 95.0 to 94.0 at width 2). In double tap it is 0.9 points or less. The int8 zone agrees with the float zone on 96.2 % of the test taps at width 1 and 96.8 % at width 2. The first export of run9 used the default XNNPACK delegate of LiteRT. Its mean accuracies differ from those of the builtin kernels by 0.11 points or less. nanoglia gives the encoder outputs of the builtin kernels and almost the same head outputs, so the loss on the board can differ by a few taps.

Size of width 1, measured on `ABCD-both-time-4x2-cnn`, seed 0, fold 0:

| Part | `.tflite` size | Total arena |
|---|---|---|
| `audio_encoder` | 20528 B | 16511 B |
| `imu_encoder` | 6360 B | 3695 B |
| `head` | 10048 B | 1295 B |

The three parts together are 36936 B of flash. On this fit, nanoglia agrees with the builtin kernels of LiteRT on 337 of 337 zones and with XNNPACK on 331. The encoders are bit-exact with the builtin kernels. At width 1, one depthwise convolution of the audio encoder amplifies a 1-step difference at its input to 26 steps, so the rounding of XNNPACK changes more zones than at width 2. The 6 taps change zone but not the accuracy: nanoglia, the builtin kernels and XNNPACK agree with the float model on 311 taps each, and give 251 correct zones (float model: 257).

### Time on the board

`mise run benchmark` on board `0bacce901d24d6ec` (64 MHz), 15 December 2026, nanoglia 0.3.0. The models come from one fit of `ABC-both-time-4x2-cnn`. Mean of 100 inferences for each part, in milliseconds. The outputs on the 5 fixed inputs of each part equal those of the LiteRT builtin kernels.

| Width | Part | Flash cache off | Flash cache on | Arena on the board |
|---|---|---:|---:|---:|
| 1 | `audio_encoder` | 88.2 | 71.7 | 16424 B |
| 1 | `imu_encoder` | 10.9 | 8.9 | 3656 B |
| 1 | `head` | 0.6 | 0.5 | 1208 B |
| 2 | `audio_encoder` | 229.2 | 185.5 | 30504 B |
| 2 | `imu_encoder` | 18.4 | 15.1 | 5640 B |
| 2 | `head` | 0.6 | 0.5 | 1208 B |

- When each board runs its own encoders, a board needs 80.7 ms at width 1 and 200.6 ms at width 2, with the cache on.
- The cache decreases the time of the encoders by 18 to 19 %. `inference` turns it on at the start.
- The second convolution takes 42 % of the audio encoder at width 1 and 54 % at width 2.
- A direct kernel for the first convolution decreases the audio encoder to 67.4 ms at width 1 and 177.7 ms at width 2. nanoglia does not include this kernel.

The reports are in [`results/board-benchmark`](results/board-benchmark/). The energy is not measured.

### Variants

Keras variants, compared with `run2` on the same folds:

| Variant | 4 x 2 | 8 x 4 |
|---|---|---|
| `cnn_hybrid_aug` (data augmentation) | +0.3 +/- 0.5 | +0.9 +/- 0.6 |
| `cnn_points` (training on the 16 x 8 points) | -13.2 | -9.2 |
| `cnn_hybrid_points` | -13.0 | -15.0 |

PyTorch `cnn_aug` (data augmentation, width 2, sweep `run8-cnn-aug`, the options and folds of `run5-double-tap`): -0.4 +/- 0.4 points double, and 0.0 +/- 0.2 with the band and double taps. Augmentation gives no gain.

Screwdriver-handle taps as extra training data (`--train-extra-conditions`): no effect on rf, logreg or cnn (changes from -1.3 to +0.2 points).

## Time differences from cross-correlation

The sweep uses the delay between the onsets of two boards. Cross-correlation of the waveforms (plain, with the phase transform, and of the envelope) gives worse delays. Measurement: `scripts/delay_quality.py` on session 2, 1498 knuckle taps of the continuous takes, mean over the 6 board pairs.

| Delay | Spread within a point | Ratio | Correlation with the distance difference | Gross errors |
|---|---|---|---|---|
| Onset | 0.076 ms | 10.7 | 0.91 | 1.6 % |
| Best cross-correlation | 0.143 ms | 7.5 | 0.60 | 31 % |
| Phase transform (worst) | 0.484 ms | 2.3 | 0.56 | 41 % |

"Ratio" is the spread between points divided by the spread within a point. In the guided takes, 29 % of the onset delays of the 6 board pairs were gross errors, because the onsets of these takes came from the 2 ms detector (see "Onsets of the guided takes"). The table is a dispersive plate, and 99.5 % of the microphone power is below 2 kHz, so the correlation has several close peaks. The sweep does not use these delays.

### Other onset pickers

Two other pickers refine the onset in the same window: the Akaike information criterion (AIC) picker, and a hybrid of AIC and the envelope. Both give a larger spread of the time differences than the current threshold picker of the labeller. Median over the 128 points of the median absolute deviation of t_board - t_A, all taps of the session:

| Session | Picker | B-A | C-A | D-A |
|---|---|---|---|---|
| Session 2 | current | 0.064 ms | 0.059 ms | 0.076 ms |
| Session 2 | AIC | 0.100 ms | 0.085 ms | 0.100 ms |
| Session 2 | hybrid | 0.145 ms | 0.103 ms | 0.134 ms |
| Session 1 | current | 0.046 ms | 0.035 ms | |
| Session 1 | AIC | 0.053 ms | 0.046 ms | |
| Session 1 | hybrid | 0.091 ms | 0.078 ms | |

The labeller keeps the current picker. The code of the other pickers is not in the repository.

### Onsets of the guided takes

The guided takes (labels `p<column>_<row>`, 167 taps of session 2, about 9 % of the session) have no labelled onsets. Their onsets came from the guided detector, which gives the start of a 2 ms frame. The loader now refines each of these onsets with the sample-level picker of the labeller, in a window around the frame start. If a board has no pick for a tap, all boards of that tap keep the frame start. This happens for 1 matched tap, where all four boards found no pick.

Gross errors of the guided time differences (more than 0.5 ms from the median of the point), session 2:

| Onsets | B-A | C-A | D-A |
|---|---|---|---|
| 2 ms frame start | 24.7 % | 27.3 % | 24.2 % |
| AIC picker | 6.0 % | 3.5 % | 6.5 % |
| Picker of the labeller | 3.1 % | 0.5 % | 2.3 % |

Sweep with the refined onsets (run15, run5 options), against run5. Accuracy on the test taps of the guided takes and of the labelled takes, all 6 configurations:

| Model | Guided taps, run5 | Guided taps, run15 | Labelled taps, run5 | Labelled taps, run15 |
|---|---|---|---|---|
| rf | 59.0 % | 78.9 % | 84.1 % | 84.2 % |
| cnn | 76.6 % | 82.5 % | 83.1 % | 84.4 % |

- The guided taps gain 20 points with rf and 6 points with the CNN. They stay about 5 points below the labelled taps with rf.
- The guided taps are not in double-tap pairs. Thus the double-tap and band double-tap values do not change for rf (+0.0 points). The single-tap accuracy of rf increases by 2.0 points, and outside the band by 2.8 points.
- The CNN also gains 1.3 points on the labelled taps, whose onsets do not change (session 2: +1.4, session 1: -0.4). The cleaner guided training taps can be the cause, or the variation of the CNN between runs. The sweep does not separate the two.
- The other sweep tables of this document use the coarse guided onsets. Their double-tap values do not change. Their rf single-tap values are about 2 points lower than with the refined onsets.

## Per-tap normalisation of the time differences

The per-tap values are the arrival times of one tap on its boards, with the zero of the first board, minus their mean, divided by their standard deviation. A common factor on the time differences of a tap, for example a change of the wave speed, does not change them. `per-tap` replaces the time differences with these values. `both` keeps the time differences and adds them. `none` uses the time differences only (see [the cluster instructions](cluster/README.md), section "Time-difference normalisation", also for the limitations).

Sweep `run12-normalisation`: 4 x 2, knuckle taps, sensors `both` and `microphone`, with time differences, rf, logreg and the PyTorch `cnn` with width 1 and learning rate 0.01, 3 seeds. The within-session runs use the boards ABCD, ABC and ABD (6 configurations for each model). The held-out session uses the boards ABC (2 configurations for each model): the model trains on one session and is tested on the other. Each value in parentheses is the difference to `none` for the same configuration: mean +/- standard error over the configurations.

Double tap:

| Model | Normalisation | Within session | Session 2 to session 1 | Session 1 to session 2 |
|---|---|---|---|---|
| rf | none | 86.0 | 68.1 | 56.0 |
| rf | per-tap | 84.5 (-1.5 +/- 0.3) | 69.5 (+1.4 +/- 0.4) | 59.5 (+3.5 +/- 1.5) |
| rf | both | 86.2 (+0.2 +/- 0.2) | 69.9 (+1.8 +/- 0.8) | 58.5 (+2.5 +/- 3.0) |
| logreg | none | 81.1 | 45.7 | 39.7 |
| logreg | per-tap | 81.5 (+0.4 +/- 0.1) | 49.1 (+3.4 +/- 0.3) | 41.0 (+1.3 +/- 1.7) |
| logreg | both | 82.0 (+0.9 +/- 0.2) | 54.0 (+8.3 +/- 1.0) | 43.4 (+3.7 +/- 1.2) |
| cnn | none | 84.3 | 66.1 | 54.6 |
| cnn | per-tap | 84.2 (-0.1 +/- 0.4) | 69.7 (+3.5 +/- 3.5) | 60.0 (+5.3 +/- 2.7) |
| cnn | both | 83.7 (-0.5 +/- 0.7) | 64.3 (-1.8 +/- 10.4) | 59.7 (+5.1 +/- 2.1) |

Double tap outside a dead band of 10 cm (see "Dead band between the zones"):

| Model | Normalisation | Within session | Session 2 to session 1 | Session 1 to session 2 |
|---|---|---|---|---|
| rf | none | 98.7 | 85.0 | 67.0 |
| rf | per-tap | 99.2 (+0.6 +/- 0.2) | 87.5 (+2.5 +/- 0.8) | 70.3 (+3.3 +/- 5.1) |
| rf | both | 99.0 (+0.3 +/- 0.2) | 87.8 (+2.8 +/- 0.6) | 69.5 (+2.5 +/- 5.3) |
| logreg | none | 98.5 | 55.0 | 44.2 |
| logreg | per-tap | 98.9 (+0.4 +/- 0.2) | 57.8 (+2.8 +/- 3.3) | 46.0 (+1.8 +/- 2.1) |
| logreg | both | 99.2 (+0.7 +/- 0.3) | 61.4 (+6.4 +/- 5.3) | 49.5 (+5.3 +/- 2.0) |
| cnn | none | 98.3 | 80.8 | 64.8 |
| cnn | per-tap | 98.2 (-0.1 +/- 0.4) | 82.5 (+1.7 +/- 3.3) | 67.0 (+2.2 +/- 1.7) |
| cnn | both | 97.7 (-0.6 +/- 0.4) | 75.3 (-5.6 +/- 10.6) | 72.2 (+7.4 +/- 0.9) |

- Within a session, the normalisation gives no useful gain. rf with `per-tap` loses 1.5 points with double taps, in all 6 configurations. All other differences are between -0.6 and +0.9 points.
- On a held-out session, most differences are gains of about +1 to +5 points. With double taps, they go from -1.8 (`cnn`, `both`) to +8.3 points (`logreg`, `both`). Each cell has only 2 configuration pairs, and the spread of the CNN is large. Thus these gains are not well established.
- The held-out runs use no standardisation per domain. This standardisation alone gives +7 to +24 points with double taps (rf, logreg and cnn, see "Session transfer"). The next section measures the per-tap normalisation together with it.
- A variant without the reference zero, which ran on the cluster only and is not in the code, normalises the time differences alone. With three boards, its `per-tap` values keep only the sign of one difference. With double taps, rf `per-tap` then loses 7.2 points within a session and about 19 to 21 points on a held-out session. Its `both` differs from `none` by -0.3 to +0.5 points within a session and by -1.2 to +9.1 points on a held-out session.

### Per-tap normalisation with the standardisation per domain

Experiment `scripts/session_transfer.py` with `--time-difference-normalisation none`, `per-tap` and `both` (runs `run4-none`, `run4-per-tap` and `run4-both`): boards ABC, both sensors, 4 x 2, knuckle taps, rf, logreg and the PyTorch `cnn` (width 1, learning rate 0.01), 10 draws. The values come from `transfer.csv`, the results without calibration taps. With `per-tap`, the time-offset methods are left out, because they need the raw differences. The table gives the double-tap accuracy with the standardisation per domain (`standardise`). Each value in parentheses is the difference to `none`: mean +/- standard error over the 10 draws.

| Direction | Model | none | per-tap | both |
|---|---|---|---|---|
| Session 2 to session 1 | rf | 83.0 | 76.0 (-7.0 +/- 0.9) | 81.0 (-2.0 +/- 0.5) |
| Session 2 to session 1 | logreg | 58.8 | 64.9 (+6.2 +/- 0.1) | 65.5 (+6.7 +/- 0.3) |
| Session 2 to session 1 | cnn | 77.5 | 78.1 (+0.6 +/- 2.2) | 74.8 (-2.7 +/- 2.6) |
| Session 1 to session 2 | rf | 71.2 | 65.5 (-5.7 +/- 0.7) | 71.1 (-0.1 +/- 0.7) |
| Session 1 to session 2 | logreg | 51.0 | 51.6 (+0.7 +/- 0.6) | 55.3 (+4.4 +/- 0.5) |
| Session 1 to session 2 | cnn | 55.5 | 57.7 (+2.2 +/- 0.9) | 62.4 (+6.9 +/- 2.4) |
| Early to late passes | rf | 89.6 | 87.4 (-2.2 +/- 0.3) | 90.3 (+0.7 +/- 0.3) |
| Late to early passes | rf | 95.3 | 94.4 (-0.8 +/- 0.3) | 95.5 (+0.3 +/- 0.3) |

Outside the dead band of 10 cm, with double taps and `standardise`, rf gives 99.2 / 95.2 / 97.7 (session 2 to session 1) and 86.0 / 80.1 / 86.6 (session 1 to session 2) for `none` / `per-tap` / `both`.

- With the standardisation, the per-tap normalisation does not improve rf, the best model between the sessions. `per-tap` loses 5.7 to 7.0 points. `both` is equal to `none` from session 1 to session 2 and loses 2.0 points from session 2 to session 1.
- logreg gains 4 to 7 points with `both`, but it stays 16 to 18 points below rf with `none`.
- The cnn changes in both directions: -2.7 and +6.9 points with `both`, with a standard error of about 2.5 points. One direction trains on the 256 taps of session 1 only.
- Without the standardisation, `both` still gives +5 to +11 points from session 1 to session 2 (rf, logreg and cnn), as in the section above. The standardisation alone gives more: rf goes from 51.8 to 71.2 % with double taps. With it, the normalisation adds nothing to rf.
- For rf with the standardisation per domain, the model of the session transfer, keep the raw time differences (`none`).

## Double tap

In session 2, the two knuckle taps of a pair are 0.36 s apart (median; 10th to 90th percentile: 0.31 to 0.47 s). This is near a natural double tap.

Sweep `run5-double-tap` with `--save-scores` (4 x 2, boards ABCD, ABC and ABD, sensors `both` and `microphone`, with time differences; PyTorch `cnn` with width 2 and learning rate 0.01). Analysis: `scripts/double_tap_analysis.py`. Mean of 6 configurations:

| Model | Single (taps of pairs) | Double | Third tap when the two taps disagree | Double, 5 % rejected | Double, 20 % rejected |
|---|---|---|---|---|---|
| rf | 84.1 | 86.0 | 87.0 | 87.9 | 92.7 |
| cnn | 83.0 | 84.6 | 85.3 | 86.5 | 91.2 |
| logreg | 79.6 | 81.1 | 82.3 | 83.1 | 88.5 |
| linsvm | 78.5 | 80.0 | 80.9 | 82.1 | 86.5 |

- The fusion method has no effect. The mean, the product of the probabilities, the more confident tap and the mean after temperature scaling are within 0.3 points of each other. The small gain of the CNN is not caused by overconfident probabilities.
- The two taps of a pair disagree in 15 to 19 % of the pairs. A third tap for these pairs adds 0.7 to 1.1 points. The simulated third tap comes from another take of the same point, so this result is optimistic.
- "Rejected" means that the pairs with the lowest fused confidence ask the user to tap again.

The double tap adds only about 2 points, because the two taps of a pair usually make the same error. The next section shows why.

## Position of the errors

Single-tap accuracy by distance from the tap point to the nearest internal zone border, `run5-double-tap`, 4 x 2, ABCD, both sensors:

| Distance to the border | rf | cnn | Share of the test taps |
|---|---|---|---|
| 5 cm | 73.0 | 69.0 | 52 % |
| 15 cm | 94.7 | 98.0 | 35 % |
| 25 cm | 95.8 | 99.4 | 10 % |
| 35 cm | 98.7 | 98.1 | 3 % |

Accuracy by group of points, mean of 6 configurations:

| Group | rf single / double | cnn single / double | Errors that go to a neighbour zone |
|---|---|---|---|
| 5 cm from an internal border | 69.7 / 74.4 | 69.2 / 71.7 | 96 to 98 % |
| Along the table edge only | 93.1 / 97.8 | 95.6 / 98.2 | 87 to 100 % |
| Centre of the zone | 96.2 / 99.5 | 98.1 / 99.0 | not applicable |

- The system finds the tap within about 10 cm. Nearly all errors are taps 5 cm from an internal border, and these go to the neighbour zone. For these taps, the choice between the two zones is close to random, and a second tap does not help.
- Away from the borders, the CNN is the best model.
- The table edges are not a problem. Only the internal borders are.

### Dead band between the zones

A dead band is a strip along each internal border where the user must not tap. The table gives the accuracy of the taps outside the band. The models trained on all points. The test points are 10 cm apart, so the band can only be measured in steps of 10 cm.

| Half-width of the band | Table area in the band | rf single / double | cnn single / double | logreg single / double | linsvm single / double | rf double, 5 % rejected | cnn double, 5 % rejected |
|---|---|---|---|---|---|---|---|
| 0 cm | 0 % | 81.7 / 86.0 | 82.4 / 84.6 | 78.6 / 81.1 | 77.6 / 80.0 | 87.9 | 86.5 |
| 10 cm | 53 % | 94.7 / 98.7 | 97.0 / 98.6 | 96.1 / 98.5 | 95.9 / 97.9 | 99.6 | 99.6 |
| 20 cm | 88 % | 96.9 / 99.3 | 98.4 / 99.1 | 96.7 / 98.8 | 97.7 / 99.0 | 99.9 | 99.7 |

The single-tap column of this table counts all test taps, also the taps without a pair, so it differs from the table of the double tap.

A band of 10 cm on each side of each internal border (20 cm wide) gives about 98.6 % with double taps, and 99.6 % when the 5 % least confident pairs ask for a new tap. Each zone keeps a target of 20 to 30 cm. A wider band gives less than 1 point more.

The `riemann` model, with the same options and folds (sweep `run7-riemann`, mean of the same 6 configurations), gives 76.2 single and 79.7 double with no band. With the 10 cm band, it gives 93.2 single and 97.2 double, and 98.7 double with 5 % rejected. With the 10 cm band and double taps, `riemann` is 0.7 to 1.5 points below the other models on average, and below rf in each of the 6 configurations. `riemann` gives no gain here.

On the 8 x 4 grid, 124 of the 128 test points are 5 cm from an internal border (the 4 corner points are 15 cm from one), so this grid cannot measure a dead band at 8 x 4.

Training without the border taps (`--train-exclude-band 5`, run9) removes from the training data the 68 points that are 5 cm from an internal border. The test taps do not change. Mean of the 6 configurations, all points / without the border points:

| Model | Single | Double | Band single | Band double | Band double, 5 % rejected |
|---|---|---|---|---|---|
| rf | 81.7 / 80.8 | 86.0 / 86.2 | 94.7 / 92.5 | 98.7 / 97.5 | 99.6 / 98.7 |
| cnn, width 2 | 82.4 / 82.5 | 84.6 / 85.3 | 97.0 / 94.0 | 98.6 / 96.1 | 99.6 / 97.7 |

The band accuracy decreases for both models in all 6 configurations. The training set keeps only 48 % of the training taps (60 of the 128 points), and the band columns test the same points that the training keeps. Thus the loss probably comes from the smaller training set, not from the border points. A training set of 48 % of the points chosen at random, without the band, would separate the two effects. This run did not do it. Training with all points stays the better choice.

#### Taps in the band

The values above assume that no tap falls in the band. Here a pair is the two taps of one double tap, on the 4 x 2 grid. A band pair is a pair on a test point 10 cm or less from an internal border. The test points in the band are 5 cm from a border. A band pair is not an error when it sends the key of its true zone. It is an error when it sends the key of another zone.

Rejection keeps the pairs whose highest mean class probability is at or above a threshold. The threshold is set to reject a target share of the pairs outside the band. All scores are out-of-fold test scores: no model scores a tap that it trained on. The takes are split in two halves with a hash of the take name. The threshold comes from the pairs outside the band of one half and is applied to the pairs of the other half. Then the two halves swap. No pair is judged with a threshold that saw a pair of its own take. On a new installation, the threshold comes from other data, so the rates may differ. Mean of the 6 configurations of the double-tap run (`run5-double-tap`):

| Target share of pairs outside the band rejected | `rf`: pairs outside the band rejected / band pairs rejected / band pairs with a wrong key | `cnn`: the same | Accuracy of the kept pairs outside the band, `rf` / `cnn` |
|---|---|---|---|
| None (no rejection) | 0 / 0 / 25.6 | 0 / 0 / 28.3 | 98.7 / 98.6 |
| 5 % | 6.1 / 41.5 / 10.1 | 5.1 / 36.5 / 12.2 | 99.6 / 99.5 |
| 10 % | 10.7 / 55.9 / 6.2 | 10.2 / 53.3 / 6.9 | 99.8 / 99.8 |
| 20 % | 20.8 / 71.8 / 2.7 | 20.4 / 71.0 / 3.1 | 99.9 / 99.9 |
| 30 % | 31.0 / 80.8 / 1.4 | 30.1 / 81.4 / 1.5 | 100.0 / 100.0 |

The row without rejection does not come from the rejection script. Its wrong-key value is 100 minus the double-tap accuracy of the band pairs (`rf` 74.4 %, `cnn` 71.7 %). Its last column is the double-tap accuracy outside the band in the 10 cm row of the table above.

The highest mean class probability separates the band pairs from the pairs outside the band with an area under the receiver operating characteristic (ROC) curve of 83 % for `rf` and `cnn`, and 80 to 81 % for `logreg`, `linsvm` and `riemann` (`riemann` from the sweep `run7-riemann`). With a target of 10 %, 6 to 7 % of the band pairs send a wrong key. Example for `rf`, if 10 % of the pairs fall in the band: the band pairs give 0.1 x 6.2 % = 0.62 % of all pairs with a wrong key. The pairs outside the band give 0.9 x 0.893 (kept) x 0.2 % = 0.16 %. The total is about 0.8 % of all pairs. For `cnn`, the same calculation gives about 0.85 %. A rejected pair is not counted as an error: the user taps again. Taps closer than 5 cm to a border were not measured.

### Board count with the dead band

Sweep `run6-boards` with `--save-scores`: all 15 subsets of the boards A, B, C and D, both sensors, with and without time differences, 4 x 2 and 8 x 4, rf, logreg and the PyTorch `cnn` (width 2, learning rate 0.01). For each board subset and model, the table keeps the time option with the higher single-tap accuracy. This choice uses the test data, so the values are a little optimistic. A subset with board D uses session 2 only, because session 1 has no board D. "Band" means the taps outside a dead band of 10 cm on each side of each internal border (see above).

Mean over the board subsets of each size, 4 x 2:

| Boards | Model | Single | Double | Band, single | Band, double | Band, double, 5 % rejected |
|---|---|---|---|---|---|---|
| 1 | cnn | 72.5 | 76.3 | 84.8 | 89.5 | 91.3 |
| 1 | logreg | 63.4 | 68.5 | 77.4 | 83.0 | 84.8 |
| 1 | rf | 56.2 | 63.6 | 70.3 | 78.3 | 79.9 |
| 2 | cnn | 78.5 | 80.8 | 93.0 | 95.4 | 97.1 |
| 2 | logreg | 76.1 | 79.9 | 93.1 | 96.0 | 97.8 |
| 2 | rf | 73.2 | 79.1 | 89.3 | 94.7 | 95.8 |
| 3 | cnn | 81.8 | 84.3 | 96.4 | 98.1 | 99.4 |
| 3 | logreg | 79.8 | 81.8 | 96.7 | 98.4 | 99.3 |
| 3 | rf | 80.0 | 84.9 | 94.9 | 98.6 | 99.5 |
| 4 | cnn | 83.0 | 84.6 | 98.3 | 99.3 | 99.9 |
| 4 | logreg | 80.2 | 82.1 | 97.6 | 98.8 | 99.2 |
| 4 | rf | 83.6 | 88.0 | 95.2 | 99.0 | 99.7 |

Double tap in the band for each board subset, 4 x 2 (the value with 5 % rejected in brackets):

| Boards | cnn | logreg | rf |
|---|---|---|---|
| A | 90.7 (93.1) | 83.6 (85.7) | 84.7 (86.8) |
| B | 92.3 (93.6) | 84.4 (86.1) | 80.1 (81.3) |
| C | 84.8 (86.8) | 79.4 (81.1) | 68.6 (70.3) |
| D | 90.2 (91.7) | 84.6 (86.3) | 79.6 (81.2) |
| AB | 97.6 (98.7) | 98.0 (99.4) | 94.5 (95.5) |
| AC | 95.0 (96.8) | 93.6 (96.5) | 94.2 (95.4) |
| AD | 92.7 (94.7) | 95.5 (97.6) | 96.9 (98.7) |
| BC | 96.1 (97.9) | 97.4 (98.4) | 97.3 (98.2) |
| BD | 97.1 (98.3) | 96.2 (98.2) | 94.1 (95.0) |
| CD | 93.8 (95.9) | 95.2 (96.9) | 91.2 (91.9) |
| ABC | 98.7 (99.7) | 98.9 (99.7) | 98.5 (99.7) |
| ABD | 97.0 (98.7) | 98.8 (99.5) | 98.2 (99.8) |
| ACD | 98.0 (99.4) | 97.1 (98.7) | 98.4 (98.8) |
| BCD | 98.6 (99.7) | 98.7 (99.4) | 99.3 (99.7) |
| ABCD | 99.3 (99.9) | 98.8 (99.2) | 99.0 (99.7) |

- Three boards are the best compromise: 98 to 99 % with double taps in the band, and 99.3 to 99.5 % when the 5 % least confident pairs ask for a new tap. A fourth board adds 0.4 to 1.2 points, and 0.5 points or less when the least confident pairs ask for a new tap.
- Two boards give 95 to 96 % on average, but the pair is important. With the CNN or logreg, the pairs AB, BC and BD reach 96 to 98 %, and rf gives 94 to 97 % with them. The pairs AC and CD are weaker (93 to 95 % on average). The distance between the two boards does not explain this alone: BD, AC and CD are all about 60 cm apart.
- One board gives 89.5 % with the CNN. One board has no time differences, and the CNN is the best model in this case.

At 8 x 4, the dead band cannot be measured (see above). "Near" is the share of taps whose predicted zone is the true zone or one of the 8 zones around it. Mean over the board subsets of each size:

| Boards | rf single / double / near | logreg single / double / near | cnn single / double / near |
|---|---|---|---|
| 1 | 34.5 / 39.9 / 76.9 | 42.2 / 48.2 / 82.1 | 46.9 / 50.7 / 92.0 |
| 2 | 51.3 / 57.4 / 93.0 | 54.5 / 61.2 / 94.7 | 50.7 / 53.8 / 96.3 |
| 3 | 57.8 / 64.2 / 97.2 | 57.8 / 64.1 / 97.2 | 51.7 / 53.8 / 98.0 |
| 4 | 61.1 / 68.1 / 97.9 | 58.8 / 64.7 / 98.6 | 57.6 / 60.1 / 98.5 |

At 8 x 4, with three boards or more, about 98 % of the taps are in the true zone or in a zone next to it.

## Session transfer

Experiment `scripts/session_transfer.py`: train on one domain, test on another. 4 x 2, boards ABC, both sensors, with time differences, rf and logreg, 10 draws. The domains are session 1, session 2, the early passes of session 2 (passes 1 and 3) and the late passes (passes 4 to 7 and the guided takes). Board B was mounted again between pass 3 and pass 4.

| Direction | Method | rf single / double | logreg single / double | In-session reference, rf |
|---|---|---|---|---|
| Session 2 to session 1 | none | 66.4 / 68.0 | 34.8 / 35.2 | 85.5 / 88.8 |
| Session 2 to session 1 | standardisation per domain | 78.6 / 81.6 | 56.1 / 59.2 | |
| Session 2 to session 1 | standardisation and 8 calibration taps per zone, weight 10 | 80.1 / 83.1 | 76.4 | |
| Session 1 to session 2 | none | 50.8 / 51.8 | 25.8 / 26.7 | 83.0 / 87.8 |
| Session 1 to session 2 | standardisation per domain | 64.7 / 70.4 | 46.6 / 50.3 | |
| Session 1 to session 2 | standardisation and 8 calibration taps per zone, weight 10 | 78.4 / 84.0 | 64.5 | |
| Early to late passes | none | 84.3 / 90.7 | 66.8 / 64.9 | 81.6 / 86.7 |
| Late to early passes | none | 88.6 / 90.5 | 87.2 / 89.2 | 88.3 / 91.7 |

The logreg values with calibration are single-tap values.

- To mount a board again does not decrease the accuracy. The loss between the sessions has another cause.
- Standardisation per domain uses the mean and the standard deviation of each feature over the taps of the domain, without labels. It gives +12 to +14 points between the sessions. The statistics also use the test taps (a transductive setting), so the result is a little optimistic. On the device, a running mean and standard deviation can do the same.
- Calibration taps are taps on known points of the new session, added to the training data with a weight. They recover most of the remaining loss. Session 1 has only 256 taps, so a model trained on session 1 gains most from them.
- Without time differences, rf falls to 24 to 40 % between the sessions.
- logreg does not transfer between the sessions without calibration.

### CNN

The same experiment with the PyTorch CNN: width 1, learning rate 0.01, at most 100 epochs, 10 draws, boards ABC. The standardisation of the CNN uses the same statistics per domain: for each board and axis of the IMU windows, the mean and the root mean square of the centred samples; for the energy and the time differences, the mean and the standard deviation. The microphone windows are already divided by their own peak. `head` calibration trains only the head of the source CNN on the calibration taps.

| Direction | Method | cnn single / double | rf single / double |
|---|---|---|---|
| Session 2 to session 1 | none | 61.9 / 63.4 | 66.4 / 68.0 |
| Session 2 to session 1 | standardisation per domain | 74.3 / 77.0 | 78.6 / 81.6 |
| Session 2 to session 1 | standardisation and 8 calibration taps per zone, weight 10 | 82.7 / 85.8 | 80.1 / 83.1 |
| Session 2 to session 1 | standardisation and 8 calibration taps per zone, head | 84.2 / 86.7 | |
| Session 1 to session 2 | none | 45.6 / 47.2 | 50.8 / 51.8 |
| Session 1 to session 2 | standardisation per domain | 51.7 / 54.2 | 64.7 / 70.4 |
| Session 1 to session 2 | standardisation and 8 calibration taps per zone, weight 10 | 70.4 / 74.2 | 78.4 / 84.0 |
| Session 1 to session 2 | standardisation and 8 calibration taps per zone, head | 67.1 / 71.8 | |
| Early to late passes | none | 79.4 / 82.7 | 84.3 / 90.7 |
| Late to early passes | none | 89.1 / 90.6 | 88.6 / 90.5 |

- Without adaptation, the CNN changes much between the draws: the standard deviation is 10 to 14 points. Standardisation decreases it to about 5 points.
- From session 2 to session 1, the CNN with calibration is better than rf by about 3 to 4 points. The head calibration trains a small part of the model, so it is a candidate for calibration on the device.
- From session 1 to session 2, the CNN is worse than rf. Session 1 has only 256 taps, and the CNN trained and tested on session 1 alone gets only 54.6 % single tap. Thus this direction probably shows the effect of the small training set more than the effect of the transfer. The experiment does not separate the two effects.
- Between the early and the late passes, with three or four boards, the CNN without adaptation is at least as good as the CNN trained on the target passes alone. Board B was mounted again between these passes, so to mount a board again does not decrease the accuracy of the CNN either.

#### Statistics from the first taps

A device cannot use the taps of the future. The causal standardisation uses the statistics of the first N taps of the target domain only and tests on the later taps. Each value is the double-tap accuracy on these later taps, boards ABC, in and outside the band. The value in parentheses uses the statistics of all the taps of the domain, also the test taps (transductive), on the same test taps.

| Direction | Model | Order | N = 8 | N = 16 | N = 64 |
|---|---|---|---|---|---|
| Session 2 to session 1 | cnn | recording | 48.1 (76.8) | 67.8 (77.2) | 68.5 (74.4) |
| Session 2 to session 1 | cnn | random | 73.4 (76.9) | 76.5 (77.7) | 77.1 (77.5) |
| Session 2 to session 1 | rf | random | 69.9 (81.8) | 75.7 (82.3) | 80.4 (83.2) |
| Late to early passes | cnn | recording | 61.4 (95.3) | 78.0 (95.3) | 92.1 (95.4) |
| Late to early passes | cnn | random | 92.0 (95.1) | 93.6 (95.0) | 94.4 (94.6) |
| Late to early passes | rf | random | 72.2 (95.9) | 81.5 (96.0) | 92.2 (96.0) |

- In recording order, the takes go row by row. The first taps then cover only a part of the table, and their statistics are not those of the session.
- In random order, 8 taps bring the CNN to 3 to 4 points of the transductive result. rf needs about 64 taps for the same difference.
- Thus a calibration that asks for a few taps spread over all the zones gives the statistics. The running statistics can then continue to update.

#### Online update of the statistics

Option `--online` of `scripts/session_transfer.py`. The statistics start from the first N taps of an order. Then each later tap is classified with the statistics of the taps before it, and after that it updates the statistics. The device keeps a count, a mean and a sum of squared deviations for each channel (Welford update). No label is used. `running`: every later tap updates the statistics. `confident t`: only a tap with a highest class probability more than t updates them. Double-tap accuracy on the taps after the first 8, boards ABC, mean of 10 draws. Results in `session-transfer/run3` of the cluster run.

| Direction | Model | Order | First 8 taps only | running | confident 0.5 | confident 0.7 | Transductive |
|---|---|---|---|---|---|---|---|
| Session 2 to session 1 | rf | recording | 39.0 | 59.7 | 59.0 | 36.8 | 81.7 |
| Session 2 to session 1 | rf | random | 69.9 | 80.7 | 79.8 | 73.8 | 81.8 |
| Session 2 to session 1 | cnn | recording | 48.1 | 70.6 | 70.5 | 69.8 | 76.8 |
| Session 2 to session 1 | cnn | random | 73.4 | 76.4 | 76.6 | 76.4 | 76.9 |
| Session 1 to session 2 | rf | recording | 42.2 | 68.7 | 60.2 | 42.4 | 70.5 |
| Session 1 to session 2 | rf | random | 58.6 | 70.3 | 60.2 | 52.0 | 70.4 |
| Session 1 to session 2 | cnn | recording | 37.6 | 51.8 | 52.0 | 52.5 | 54.3 |
| Session 1 to session 2 | cnn | random | 52.0 | 54.2 | 54.4 | 54.7 | 54.2 |
| Early to late passes | rf | recording | 41.2 | 83.6 | 84.4 | 83.9 | 91.0 |
| Early to late passes | rf | random | 76.2 | 90.0 | 89.8 | 86.3 | 90.9 |
| Early to late passes | cnn | recording | 62.3 | 80.8 | 80.8 | 81.1 | 82.0 |
| Early to late passes | cnn | random | 79.1 | 82.0 | 82.1 | 82.0 | 82.0 |
| Late to early passes | rf | recording | 54.7 | 78.3 | 79.7 | 64.3 | 95.8 |
| Late to early passes | rf | random | 72.2 | 94.9 | 94.8 | 91.7 | 95.9 |
| Late to early passes | cnn | recording | 61.4 | 94.3 | 94.3 | 94.3 | 95.3 |
| Late to early passes | cnn | random | 92.0 | 95.1 | 95.2 | 95.2 | 95.1 |

- In random order, the running statistics give almost the transductive result. For rf, the difference is at most 1.2 points in the four directions, against 12 to 24 points with the first 8 taps only. For the CNN, the first 8 taps are already within 2.2 to 3.5 points of the transductive result.
- In recording order, rf stays 18 to 22 points below the transductive result in two of the four directions, and 2 to 7 points below in the other two. The takes visit the points row by row, so the running statistics come from a part of the table only. The rf features encode the position directly, so a position-biased mean moves the decision. The CNN loses less: 1 to 2 points within session 2, about 6 points from session 2 to session 1. This explanation agrees with the data, but no experiment tests it directly.
- A confidence gate gives no consistent gain. For rf in recording order within session 2, the threshold 0.5 gains about 1 point. In other directions, 0.7 loses up to 26 points, and 0.5 loses 10 points from session 1 to session 2 in random order. rf is cautious: its median highest probability is about 0.6, and the few taps above a high threshold come from one or two zones. These taps move the mean toward those zones.
- The CNN is overconfident: its median highest probability is 0.96, and its lowest is 0.33. At the threshold 0.5, the gate accepts almost every tap and has almost no effect. Higher thresholds reject more taps. At 0.7 the double-tap accuracy changes by less than 1 point, and at 0.9 by -2.1 to +1.2 points.
- Thus the device must update the statistics with every tap, without a confidence gate. A short calibration with taps spread over the zones gives a good start.

#### Second training

Option `--cnn-second-training` of `scripts/session_transfer.py`: each CNN trains again from its best epoch, on the same taps, with the learning rate 0.001 and at most 50 epochs. Boards ABC, double taps, 10 draws, the same draws with and without the option (cluster job 3538338 on 2026-12-29). Each value is the accuracy without / with the second training. The gain is the mean and the standard error of the paired differences.

| Direction | Method | All taps | Gain | Outside the band | Gain |
|---|---|---|---|---|---|
| Session 2 to session 1 | none | 63.7 / 60.2 | -3.4 +/- 2.7 | 73.5 / 68.3 | -5.2 +/- 3.5 |
| Session 2 to session 1 | standardisation per domain | 77.5 / 78.6 | +1.1 +/- 1.0 | 93.5 / 95.0 | +1.5 +/- 1.7 |
| Session 2 to session 1 | standardisation and 8 calibration taps per zone, weight 10 | 84.5 / 88.1 | +3.6 +/- 1.3 | 99.3 / 100.0 | +0.7 +/- 0.7 |
| Session 2 to session 1 | standardisation and 8 calibration taps per zone, weight 1 | 81.2 / 88.6 | +7.3 +/- 1.3 | 95.3 / 99.3 | +4.0 +/- 1.0 |
| Session 2 to session 1 | standardisation and 8 calibration taps per zone, head | 85.8 / 85.8 | 0.0 +/- 0.8 | 98.4 / 98.3 | 0.0 +/- 0.5 |
| Session 1 to session 2 | none | 47.2 / 58.4 | +11.2 +/- 3.7 | 56.0 / 68.0 | +12.0 +/- 5.1 |
| Session 1 to session 2 | standardisation per domain | 55.5 / 57.6 | +2.2 +/- 1.0 | 64.2 / 66.3 | +2.0 +/- 1.1 |
| Session 1 to session 2 | standardisation and 8 calibration taps per zone, weight 10 | 74.7 / 76.4 | +1.7 +/- 0.9 | 85.8 / 87.8 | +2.0 +/- 1.4 |
| Session 1 to session 2 | standardisation and 8 calibration taps per zone, weight 1 | 75.1 / 78.7 | +3.6 +/- 1.8 | 85.2 / 90.7 | +5.4 +/- 1.6 |
| Session 1 to session 2 | standardisation and 8 calibration taps per zone, head | 72.6 / 73.3 | +0.7 +/- 0.5 | 86.8 / 87.5 | +0.7 +/- 0.8 |

- With calibration taps in the training, the second training helps on all taps in both directions. Outside the band, the gain with the weight 10 is not clear. With the calibration of the head only, it gives no clear gain.
- Without adaptation, it helps from session 1 to session 2 only. The loss in the other direction is within 2 standard errors. The second training does not replace the calibration.
- Cross-validation inside one session (3 seeds, 5 folds): +2.0 +/- 0.7 points on session 2 (84.9 to 86.9), and -5.7 +/- 4.1 on session 1, which has only 256 taps. The compression experiment gives +4.7 points on session 2 (see [`results/compression/report.md`](results/compression/report.md)). It standardises each IMU axis and the log-energy with the training taps. The cross-validation here uses the inputs of the sweep, with one scale for all the IMU axes. The size of the gain thus depends on the setup.
- The draws share the same test taps, so the standard errors are optimistic.

## Rejection on another session

Does confidence rejection work when the model runs on another recording session? Experiment: boards ABC, both sensors, with time differences, 4 x 2, knuckle taps, 3 seeds, `cnn` with width 1 and learning rate 0.01 (sweeps `run13-test-s1`, `run13-test-s2`, `run13-within-s1` and `run13-within-s2`). The threshold on the pair confidence comes from the out-of-fold scores of the cross-validation of the training session alone. It rejects a target share of the pairs there. The same threshold then applies to the held-out session. Analysis: `scripts/rejection_transfer.py`, with all numbers and the figure in `results/rejection-transfer`.

Test session 1 means a model trained on session 2 (1665 taps). Test session 2 means a model trained on session 1 (256 taps). "Standardised" is standardisation per domain (see "Session transfer"), for the held-out session and for the cross-validation (`scripts/standardised_scores.py`, rf and logreg only). Each cell of a threshold column is the real share of rejected pairs and the accuracy of the kept pairs. "Expected" is the accuracy of the kept pairs in the training session at the 5 % threshold. "Own 5 %" is the accuracy when the threshold rejects 5 % of the held-out confidences instead. The expected calibration error (ECE) is given for the cross-validation of the held-out session alone and for the held-out transfer.

All pairs:

| Test session | Model | Features | No rejection | Target 5 % | Target 10 % | Target 20 % | Expected | Own 5 % | ECE in session / held-out |
|---|---|---|---|---|---|---|---|---|---|
| 1 | cnn | plain | 59.1 | 10.4 / 60.5 | 15.9 / 61.3 | 26.6 / 64.9 | 85.5 | 60.4 | 3.2 / 22.0 |
| 1 | logreg | plain | 35.2 | 10.2 / 37.7 | 15.6 / 37.3 | 28.4 / 37.5 | 84.2 | 35.9 | 6.2 / 44.8 |
| 1 | rf | plain | 67.7 | 48.2 / 78.4 | 63.8 / 86.3 | 78.9 / 85.2 | 89.9 | 69.0 | 27.3 / 23.6 |
| 2 | cnn | plain | 50.3 | 0.2 / 50.4 | 0.4 / 50.5 | 1.9 / 50.8 | 56.9 | 51.5 | 3.0 / 24.5 |
| 2 | logreg | plain | 26.5 | 13.7 / 27.9 | 21.7 / 28.5 | 36.1 / 30.4 | 86.8 | 27.2 | 3.8 / 44.7 |
| 2 | rf | plain | 51.0 | 26.6 / 59.3 | 42.8 / 65.4 | 62.1 / 75.3 | 91.2 | 52.9 | 17.1 / 7.1 |
| 1 | logreg | standardised | 59.1 | 10.7 / 60.3 | 14.1 / 60.0 | 33.9 / 65.4 | 84.2 | 59.5 | 6.2 / 20.1 |
| 1 | rf | standardised | 81.0 | 24.0 / 87.7 | 35.4 / 87.1 | 48.2 / 88.9 | 90.0 | 82.4 | 27.3 / 25.7 |
| 2 | logreg | standardised | 50.2 | 37.6 / 58.8 | 47.6 / 61.1 | 64.2 / 65.0 | 86.8 | 51.5 | 3.8 / 5.7 |
| 2 | rf | standardised | 71.0 | 28.2 / 79.0 | 46.6 / 81.3 | 67.8 / 85.4 | 91.2 | 72.7 | 17.6 / 28.6 |

Pairs outside the dead band of 10 cm (threshold and target share also from these pairs). The selection of these pairs uses their true tap point, which a device does not know. Thus the "Own 5 %" column of this table is not free of labels:

| Test session | Model | Features | No rejection | Target 5 % | Target 10 % | Target 20 % | Expected | Own 5 % | ECE in session / held-out |
|---|---|---|---|---|---|---|---|---|---|
| 1 | cnn | plain | 70.6 | 21.1 / 76.8 | 36.1 / 82.6 | 52.8 / 85.9 | 99.3 | 71.3 | 6.1 / 14.5 |
| 1 | logreg | plain | 46.7 | 37.2 / 53.1 | 51.7 / 55.2 | 63.9 / 58.5 | 99.2 | 46.8 | 7.7 / 33.1 |
| 1 | rf | plain | 85.0 | 85.6 / 100.0 | 94.4 / 100.0 | 95.0 / 100.0 | 99.4 | 86.5 | 27.1 / 37.5 |
| 2 | cnn | plain | 58.8 | 0.2 / 59.0 | 0.5 / 59.1 | 1.9 / 59.5 | 64.3 | 60.4 | 3.8 / 17.3 |
| 2 | logreg | plain | 27.0 | 22.1 / 29.9 | 32.0 / 31.4 | 49.1 / 36.4 | 99.4 | 27.5 | 3.0 / 49.4 |
| 2 | rf | plain | 61.4 | 57.4 / 89.7 | 66.4 / 94.7 | 78.0 / 97.0 | 99.4 | 62.6 | 17.2 / 14.4 |
| 1 | logreg | standardised | 75.0 | 41.1 / 77.4 | 53.3 / 79.8 | 65.6 / 77.4 | 99.2 | 75.4 | 7.7 / 13.9 |
| 1 | rf | standardised | 96.7 | 48.3 / 100.0 | 63.3 / 100.0 | 77.2 / 100.0 | 99.4 | 96.5 | 27.1 / 36.5 |
| 2 | logreg | standardised | 58.7 | 46.3 / 70.9 | 61.7 / 75.7 | 81.8 / 83.7 | 99.4 | 59.6 | 3.0 / 4.1 |
| 2 | rf | standardised | 86.0 | 57.6 / 95.6 | 66.8 / 96.9 | 84.3 / 99.4 | 99.4 | 87.5 | 17.5 / 39.5 |

- A threshold from one session cannot be trusted on another session. For a target of 5 %, the real share of rejected pairs is 0.2 to 48 % with plain features and 11 to 38 % with standardised features over all pairs. Over the pairs outside the band, it is 0.2 to 86 % and 41 to 58 %.
- `cnn` and `logreg` become overconfident. Their ECE goes from 3 to 8 % in session to 14 to 49 % on the held-out session (plain features). The CNN trained on session 1 rejects almost nothing.
- `rf` is underconfident also in one session, so its ECE does not show the problem. Its confidence falls on a new session, and a fixed threshold rejects too much. The kept pairs are then accurate, but a threshold for 5 % rejects 24 to 48 % of all pairs and 48 to 86 % of the pairs outside the band.
- The confidence also ranks the errors worse. The area under the receiver operating characteristic curve for correct against wrong pairs is 70 to 98 % in session and 55 to 85 % on the held-out session (`calibration.csv`).
- A threshold set as a quantile of the confidences of all the new pairs needs no labels, and it rejects the target share. It gives little accuracy: at 5 %, 0.4 to 1.9 points more than no rejection over all pairs.
- Standardisation per domain raises the accuracy and, for `logreg` tested on session 2, repairs the calibration. It does not make the threshold transferable.
- A new installation needs a threshold from its own taps. This experiment does not test a threshold from calibration taps.

Limits: there are only two sessions, and session 1 is small. The tables pool the 3 seeds, so each pair counts 3 times. Session 1 has 128 distinct pairs, 60 of them outside the band. Session 2 has 747, 358 of them outside the band. For example, the 100.0 % of rf tested on session 1 outside the band rests on about 9 kept pairs. The cluster job is 3465634. The held-out session has the same tap points as the training session, but the cross-validation tests on points that the model did not see. The two models are also not the same: the cross-validation models train on four fifths of the training session.

## Tap detection

Experiment `scripts/gate_analysis.py`: the energy detector of the recordings (`detect_onsets`, 15 dB, refractory period 0.25 s) on the labelled continuous takes, with detections matched one to one to the labelled taps within 30 ms. An event is the detections of boards A, B and C within 30 ms. Board D is not used, because session 1 has no board D. The microphone level is the 300 Hz high-pass level in dB above the median of the take. Each gate is chosen on one session and tested on the other.

| False / missed events | No gate | Microphone level at least 40 dB |
|---|---|---|
| Session 1 (256 taps) | 104 / 79 | 4 / 79 |
| Session 2 (1754 taps) | 265 / 148 | 33 / 151 |

- With an IMU noise floor from the 2 s before the event, both sessions choose a microphone level of at least 40 dB and no IMU gate. An IMU gate gives no consistent gain over it.
- The labeller measures the IMU noise from 300 to 50 ms before the event. This window can contain the previous tap, and then the IMU gate looks better than it is. On session 1, the gate "microphone at least 15 dB and IMU at least 15 dB on 2 boards" gives 8 false and 79 missed events with this window, and 52 false and 85 missed events with the 2 s noise floor. Without a gate: 104 and 79.
- Most missed taps come from the refractory period. Mostly, a false detection starts it, 0.13 to 0.14 s before the tap (medians of the two sessions). On session 2, 136 of the 765 missed board taps come after a previous tap less than 0.25 s before. The false detection has its energy mainly below 300 Hz. The table ringing is a probable source, but the analysis does not prove it. The gates act after the refractory period, so no gate recovers these taps.
- In the noise takes of session 2, the 40 dB gate keeps 0 of 70 events for speech and 15 of 78 for objects that are put down or moved.

Limits: the labeller accepts a tap only at microphone levels of at least 25 to 40 dB. A weak tap, and a strong tap on the shared clock (session 2), also need an IMU level of at least 12 dB on one board. A real tap below these levels has no label, so the missed taps of these gates are biased low. The microphone reference is the median of the whole take, which a device cannot compute while it records.

## Live demonstration

`scripts/live_demonstration.py` and `src/touchwood/live.py` run the detection, the features and the classification on the stream of the boards (procedure in `README.md`). The measurements below use a replay of recorded takes of session 2 through the same code, with boards A, B and C. No real board ran the program.

Differences to the offline pipeline:

- The detector is the energy detector of "Tap detection", with the 40 dB microphone gate. The gate applies before the refractory period of 0.25 s, and the median floors come from the last 10 s instead of the whole take. The offline measurement applies the gate after the refractory period.
- The onset of each board is the sample-level pick of `taps.pick_onset`, in a window of 6 ms around the centre of the event on the shared clock, as `scripts/label_sequence.py` does. The centre comes from the live detection, not from the labeller.
- The clocks are fitted on the newest 12 s of each board. The offline loader fits the whole take.
- A board takes part after 2 s of audio and 8 sync frames. The detector skips the taps of the first 2 s of a stream.

Live path against offline path on the same takes (the whole of pass 3 and of pass 5, boards ABC). The offline taps are the labelled taps that `load_recordings` returns. Each live tap belongs to the labelled tap with the nearest onset on board A, if it is less than 30 ms away:

| Measure | Pass 3 | Pass 5 |
|---|---|---|
| Labelled taps found by the live path | 252 of 256 (98.4 %) | 251 of 253 (99.2 %) |
| Live taps without a label | 6 | 3 |
| Onsets identical to 0.01 sample (A / B / C) | 85.3 / 92.1 / 91.7 % | 87.3 / 92.0 / 92.4 % |
| Onsets within 1 sample, 0.0625 ms (A / B / C) | 96.8 / 99.2 / 98.4 % | 98.4 / 98.8 / 98.4 % |
| Microphone features identical | 96.8 % | 95.9 % |
| IMU features identical (756 and 753 windows) | 95.2 % | 95.0 % |
| Time differences, median error (B-A / C-A) | 0.4 / 0.3 us | 0.2 / 0.2 us |
| Time differences, 95th percentile of the error | 26 / 19 us | 29 / 25 us |
| Time differences, largest error | 4.4 / 0.7 ms | 10.1 / 1.8 ms |

- When the rounded onset is the same, the window, the microphone features and the IMU window are the same to the last bit (`tests/test_live.py`). Features differ only when the onset moves by one sample or more.
- The largest onset differences are 60 to 240 samples (4 to 15 ms). They come from taps where the centre of the live event is not the centre of the labeller and the picker finds another crossing. They are 1 to 2 % of the taps.
- The live taps without a label are real impacts that the labeller leaves out: the setup taps before the tapping period and the slips of the operator.
- All live taps used the shared clock (`sync_frames`) and the three boards.

Accuracy of the replay against the accuracy of the offline taps. The model is the rf of session 2 without pass 3 (`--no-selection`, boards ABC). Both start from the fixed statistics of 64 taps of pass 5 (8 in each zone, random order), as after a calibration. The offline reference runs the same classifier code on the offline features of the same 116 labelled taps (20 s to 120 s of pass 3):

| Path | Single | Double |
|---|---|---|
| Offline taps | 88.9 % | not measured |
| Replay | 87.1 % (116 taps) | 89.5 % |

- The replay finds 99.1 % of the labelled taps of this part. The difference to the offline path is -1.8 points, within the noise of 116 taps.
- The same test with statistics that start from the same 64 taps and keep updating with every tap (`--running-statistics`) gave 62.4 % offline and 63.8 % for the replay. The takes of a pass visit the table row by row, so the running statistics follow the row of the table (see "Online update of the statistics"). The statistics are therefore fixed after a calibration by default.
- Guided takes in random order of the points, 103 taps after the first 64 (`--warmup-taps 64`), model without these takes (`--exclude-take '^p\d+_\d+$'`, `--no-selection`), offline features through the same classifier: 93.2 % single-tap accuracy with the statistics fixed after 64 taps (the default without calibration), and 94.2 % with running statistics. In random order the two do not differ in this test. The replay of the guided takes is not a good test: each take is a separate stream, and most of its taps come in the first 2 s, which the detector skips.
- With boards ABCD the replay of 60 s of pass 7 runs without error. The model of this check was trained on pass 7 and its accuracy is not a result.

Latency of a tap, from the host arrival of the block that holds the onset to the end of the classification:

| Replay | Median | 95th percentile | Largest |
|---|---|---|---|
| Without wait (`--replay-fast`), 109 taps | 131 ms | 135 ms | 143 ms |
| Real-time speed, 43 taps | 150 ms | 169 ms | 184 ms |

The wait for the data of the windows is 112 ms (median). The IMU window needs 100 samples after the onset. The processing of the detector is 3 to 4 ms and the classification is 15 ms (rf with 200 trees on one thread). The replay of a take with three boards runs at 0.08 times real time on one thread of the development machine.

Noise takes of session 2: the silence takes and the speech take give no tap. The take with objects that are put down and moved gives 18 taps in 60 s.

## Single-board firmware

`firmware/inference` runs on one board: it detects a tap, cuts the windows, and runs the int8 CNN (see `firmware/README.md`). Its model is the `cnn` for board B with both sensors, without time differences, at width 1 and learning rate 0.01, on the 4 x 2 grid. `scripts/train_single_board.py` trains it on the 1665 knuckle taps of board B in session 2. One point differs from the sweep: the IMU axes and the log-energy are standardised with the statistics of the training taps (see "Session transfer"), because the firmware continues these statistics with its own taps. Nothing of this section is measured on a board.

### Accuracy in one session

One cross-validation of 5 folds grouped by tap point, seed 0, with the folds of the sweep. Each fold has its own fit and its own int8 export. Float model:

| Width | Single | Double | Band single | Band double |
|---|---|---|---|---|
| 1 | 74.3 | 79.0 | 87.5 | 89.9 |
| 2 | 74.0 | 77.4 | 88.7 | 93.2 |

These values agree with the single-board values of the sweep (see "Board count with the dead band"). The firmware uses width 1: the audio encoder at width 2 needs about 3.6 times the operations and 2.6 times the time on the board (see "Time on the board"). One seed does not show a clear difference between the widths.

The final fit uses all 1665 taps: 1370 to fit and 295 to stop the training. It has no held-out tap. Its int8 export agrees with the float model on 1617 of the 1665 training taps.

### Firmware code against the host

`scripts/inference_parity.py` runs the pipeline source of the firmware on the PC (`host/inference-check`), with the portable C kernels of CMSIS-NN. The board uses the Arm kernels.

Same windows. The firmware code gets the raw windows of the host loader, for the final fit and the 5 folds (3330 taps):

- The int8 inputs of the microphone encoder and of the IMU encoder are equal on all values. The standardised log-energy differs by 2.5e-6 at most.
- The zone probabilities are equal to those of the int8 model on the builtin kernels of LiteRT on 3328 taps. On 2 taps one probability differs by one int8 step. The zone is equal on all taps.

Replayed takes. The firmware code gets each take of board B of session 2 as the board receives it (microphone blocks and IMU reads with their board timestamps), detects the taps and cuts its own windows. The labelled taps are the 1665 taps of the host loader, matched within 30 ms:

| Measure | Value |
|---|---|
| Labelled taps found | 1608 of 1665 |
| Missed in the first second of a take, where the detector does not run | 33 |
| Missed later | 24 |
| Detections without a label in the labelled takes | 20 |
| Detections in the 5 noise takes (one of them contains taps) | 21 |
| Onset difference to the label, 95 % of the taps | 0.31 samples or less |
| Same microphone window as the host | 1535 of 1608 (1589 within 1 sample) |
| Same IMU window as the host | 1576 of 1608 (1607 within 1 sample) |
| Same zone as the host int8 model, final fit | 1599 of 1608 |
| Same zone on the taps with the two host windows, final fit | 1509 of 1509 |

A recording starts in the first second of some guided takes, so the 33 taps are not a fault of the detector on a board that runs continuously. A threshold of 35 dB finds 20 more taps and gives 6 more detections without a label and 7 more in the noise takes. The firmware keeps 40 dB.

Held-out taps. Each fold classifies its own test taps from the replayed takes, so no tap is scored by a fit that trained on it. Mean of the 5 folds:

| Pipeline | Single | Double | Band single | Band double |
|---|---|---|---|---|
| Host int8 model, host windows, all test taps | 73.7 | 78.6 | 86.1 | 89.5 |
| Firmware code, statistics of the training taps | 74.0 | 78.7 | 86.3 | 89.7 |
| Firmware code, running statistics | 74.3 | 79.6 | 86.1 | 89.1 |

The firmware code loses no accuracy against the host. The firmware values use the taps that the detector found (1608 of 1665). The running statistics start from the training statistics with the weight of 16 taps and continue over the takes in recording order. In one session they change the zone of 87 of the 1509 taps with the host windows, and the accuracy stays the same.

### Another session

The final fit, trained on session 2, on the replayed take of board B of session 1 (251 of the 256 labelled taps found). Board B is the same board at the same nominal position.

| Statistics | Single | Double | Band single | Band double |
|---|---|---|---|---|
| Training statistics | 39.4 | 39.0 | 50.4 | 50.8 |
| Running, prior weight of 16 taps (firmware) | 44.2 | 43.9 | 55.5 | 54.2 |
| Running, prior weight of 4 taps | 45.8 | 45.5 | 56.3 | 57.6 |
| Running, prior weight of 64 taps | 44.2 | 43.1 | 55.5 | 55.9 |

- One board loses much more between the sessions than three boards (see "Session transfer"). The running statistics give about 5 points. The prior weight has little effect.
- Session 1 alone is too small for one board: its cross-validation (256 taps, 5 folds by tap point) gives 46.7 single, 51.4 double, 52.1 band single and 55.8 band double.
- With session 2 added to the training taps of each fold, the same folds of session 1 give 67.7 single, 71.2 double, 86.8 band single and 88.5 band double (float model, `--extra-training-sessions`). The test points of a fold are not in its session 1 training taps, but session 2 has taps on the same points.
- Thus a board on a new day needs labelled taps of that day in the training set. With about 200 such taps and session 2, the accuracy outside the band is near the accuracy in one session. `firmware/README.md` gives the procedure.

Limits: one seed. Session 1 has 59 pairs outside the band. The cross-validation with session 2 is not replayed through the firmware code.

## Two-board firmware

`firmware/inference` with the roles `pair-main` and `pair-secondary` classifies a tap with the boards A and B (see `firmware/README.md`). All the computation runs on the two boards. Its model is the `cnn` for AB with both sensors and the time difference, at width 1 and learning rate 0.01, on the 4 x 2 grid. `scripts/train_single_board.py --boards AB` trains it on the 1665 knuckle taps of session 2 that both boards recorded. As for one board, the IMU axes and the log-energy of each board, and the time difference, are standardised with the statistics of the training taps. Nothing of this section is measured on a board.

### Accuracy in one session

One cross-validation of 5 folds grouped by tap point, seed 0, with the folds of the sweep. Float model:

| Width | Single | Double | Band single | Band double |
|---|---|---|---|---|
| 1 | 80.9 | 83.1 | 96.4 | 97.0 |
| 2 | 81.9 | 83.6 | 98.2 | 99.5 |

The sweep gives 94.6 (width 1) and 95.4 (width 2) for the mean of the pairs of boards, outside the band with double taps (see "Width"). AB is one of the best pairs. One seed does not separate the two widths. The firmware uses width 1, for the inference time.

### Firmware code against the host

`scripts/pair_parity.py` runs the pipeline source of the firmware for both boards on the PC (`host/inference-check`), with the portable C kernels of CMSIS-NN. The message of the secondary board goes through its text line to the matcher of the main board.

Same windows and the time difference of the host, for the final fit and the 5 folds (3330 taps): the int8 inputs of the head are equal on all 329670 values, and the zone probabilities are equal to those of the int8 model on the builtin kernels of LiteRT on all taps.

Replayed takes. The firmware code gets each take of session 2 as the two boards receive it: the microphone blocks with their recorded sync frames, and the IMU reads, in the order of their arrival on the PC. Each board detects its taps and converts its onsets to the shared clock with the latest 32 sync points. The host uses line fits over the whole take. Final fit, statistics of the training taps:

| Measure | Value |
|---|---|
| Labelled taps that both boards heard and matched | 1566 of 1665 |
| Taps of the main board alone in the labelled takes | 45 |
| Taps of the secondary board alone in the labelled takes | 15 |
| Matched taps without a label in the labelled takes | 17 |
| Matched taps in the 5 noise takes (one of them contains taps) | 18 |
| Time difference against the host, taps with the host onsets on both boards (994 taps) | 95 % within 0.73 us, maximum 1.19 us |
| Time difference against the host, all matched taps | median 0.00 us, 95 % within 50.8 us |
| Same zone as the host int8 model | 1550 of 1566 |

- The conversion to the shared clock on the board agrees with the host to about 1 us. The larger differences come from the onsets: one sample of onset difference on one board is 62.5 us.
- A tap needs a detection on both boards. The 99 labelled taps without a match include the taps in the first second of a take, where the detectors do not run (33 for board B alone, see "Single-board firmware").

Held-out taps. Each fold classifies its own test taps from the replayed takes. Mean of the 5 folds:

| Pipeline | Single | Double | Band single | Band double |
|---|---|---|---|---|
| Host int8 model, host windows, all test taps | 80.8 | 82.8 | 96.1 | 97.8 |
| Firmware code, statistics of the training taps | 80.2 | 82.4 | 96.1 | 97.8 |
| Firmware code, adaptation of the first 64 taps | 81.2 | 82.4 | 96.6 | 98.8 |

The firmware path loses no accuracy against the host. The firmware values use the taps that both boards detected (1566 of 1665).

Limits: one seed. No replay of another session: session 1 has no sync frames, so its time differences come from the arrival times on the PC and the boards cannot reproduce them. The single-board model lost most of its accuracy on another session (see "Another session"), and the same is expected here: train with the taps of the new session.

## Conclusions

- Use the 4 x 2 grid with double taps, three boards and time differences. Two boards (for example AB) are possible, with about 2 points less.
- Draw 8 targets with a band of 20 cm between neighbour zones. In one session, this gives about 98.6 % with double taps, and 99.6 % when the least confident pairs ask for a new tap.
- rf and the PyTorch CNN (width 2) have almost the same accuracy. The CNN is better away from the borders.
- A new installation needs feature standardisation on its own taps and a short calibration. With the CNN, the statistics of 8 taps in random order give a result 2 to 4 points below that of the statistics of all the taps. Then every tap updates the statistics, without a confidence gate (see "Online update of the statistics").
- A rejection threshold from another session does not transfer (see "Rejection on another session").

## Open work

- A new session to test the design: boards mounted again, natural double taps, calibration taps at the start.
- A model that estimates the position, to reject taps in the dead band on the device.
- A tap detector that ignores the low-frequency ringing, or applies the gate before the refractory period, to recover the missed taps.
- The two-board firmware on two boards: the shared clock from the hardware times, the relay, and the accuracy on new taps. Then a radio link between the boards in place of the relay on the laptop.
- The single-board firmware on a board: the time of the complete pipeline, and the accuracy on new taps.
- In the firmware: the rejection of taps in the dead band or with low confidence, and the fusion of several boards.
