# Sweep summary

- units: 25047, configurations: 1749, zone grids: 16x8, 4x2, 8x4
- incomplete configurations: 0 (fewer units than outer folds x seeds). They are left out of the rankings and the comparisons below. They stay in `configurations.csv`.
- accuracy is the share of correct zones on the outer test folds; chance level is 1 over the number of zones
- the spread is the standard deviation over the units; it is empty (`-`) for a configuration with one unit
- 1089 configurations have a training fraction below 1. They appear in the learning curve only; the rankings and the other comparisons use the training fraction 1

> Caveat for the zone grid 16x8: each zone is one square, and the two taps of a square fall in different folds. A test tap has its twin in the training set. The result measures the recognition of an already seen square, not the localisation of a tap on an unseen square. Do not compare it with the grids 4x2 and 8x4.

## Zone grid 16x8: best 15 complete configurations

| zones | model | boards | sensors | time_differences | units | accuracy_mean | accuracy_std | balanced_accuracy_mean |
|---|---|---|---|---|---|---|---|---|
| 16x8 | linsvm | ABC | both | True | 6 | 0.458 | 0.031 | 0.458 |
| 16x8 | linsvm | ABC | both | False | 6 | 0.447 | 0.029 | 0.447 |
| 16x8 | linsvm | AC | both | True | 6 | 0.398 | 0.030 | 0.398 |
| 16x8 | linsvm | AC | both | False | 6 | 0.387 | 0.029 | 0.387 |
| 16x8 | linsvm | BC | both | True | 6 | 0.371 | 0.024 | 0.371 |
| 16x8 | linsvm | BC | both | False | 6 | 0.362 | 0.030 | 0.362 |
| 16x8 | linsvm | ABC | imu | True | 6 | 0.358 | 0.029 | 0.358 |
| 16x8 | linsvm | AB | both | True | 6 | 0.355 | 0.016 | 0.355 |
| 16x8 | linsvm | AB | both | False | 6 | 0.354 | 0.017 | 0.354 |
| 16x8 | knn | ABC | both | True | 6 | 0.348 | 0.020 | 0.348 |
| 16x8 | linsvm | ABC | imu | False | 6 | 0.341 | 0.031 | 0.341 |
| 16x8 | knn | ABC | both | False | 6 | 0.335 | 0.018 | 0.335 |
| 16x8 | knn | ABC | imu | True | 6 | 0.335 | 0.013 | 0.335 |
| 16x8 | knn | AB | both | True | 6 | 0.318 | 0.025 | 0.318 |
| 16x8 | knn | ABC | imu | False | 6 | 0.316 | 0.021 | 0.316 |

> Caveat for the zone grid 16x8: each zone is one square, and the two taps of a square fall in different folds. A test tap has its twin in the training set. The result measures the recognition of an already seen square, not the localisation of a tap on an unseen square. Do not compare it with the grids 4x2 and 8x4.

## Zone grid 4x2: best 15 complete configurations

| zones | model | boards | sensors | time_differences | units | accuracy_mean | accuracy_std | balanced_accuracy_mean |
|---|---|---|---|---|---|---|---|---|
| 4x2 | rf | ABC | both | True | 15 | 0.855 | 0.051 | 0.854 |
| 4x2 | linsvm | ABC | both | True | 15 | 0.846 | 0.068 | 0.848 |
| 4x2 | rf | BC | both | True | 15 | 0.843 | 0.060 | 0.842 |
| 4x2 | rf | ABC | imu | True | 15 | 0.841 | 0.061 | 0.839 |
| 4x2 | logreg | ABC | imu | True | 15 | 0.833 | 0.063 | 0.832 |
| 4x2 | linsvm | ABC | both | False | 15 | 0.829 | 0.045 | 0.832 |
| 4x2 | logreg | ABC | both | True | 15 | 0.824 | 0.063 | 0.825 |
| 4x2 | rf | ABC | microphone | True | 15 | 0.819 | 0.060 | 0.820 |
| 4x2 | linsvm | ABC | imu | True | 15 | 0.816 | 0.071 | 0.816 |
| 4x2 | rf | BC | imu | True | 15 | 0.815 | 0.059 | 0.814 |
| 4x2 | linsvm | AC | both | True | 15 | 0.814 | 0.072 | 0.816 |
| 4x2 | logreg | AB | imu | True | 15 | 0.813 | 0.062 | 0.812 |
| 4x2 | linsvm | AB | both | True | 15 | 0.809 | 0.046 | 0.810 |
| 4x2 | logreg | ABC | both | False | 15 | 0.806 | 0.071 | 0.807 |
| 4x2 | logreg | AC | imu | True | 15 | 0.804 | 0.083 | 0.805 |

## Zone grid 8x4: best 15 complete configurations

| zones | model | boards | sensors | time_differences | units | accuracy_mean | accuracy_std | balanced_accuracy_mean |
|---|---|---|---|---|---|---|---|---|
| 8x4 | logreg | ABC | imu | True | 15 | 0.604 | 0.080 | 0.604 |
| 8x4 | rf | ABC | imu | True | 15 | 0.597 | 0.063 | 0.597 |
| 8x4 | logreg | ABC | imu | False | 15 | 0.590 | 0.081 | 0.590 |
| 8x4 | logreg | BC | imu | True | 15 | 0.579 | 0.070 | 0.579 |
| 8x4 | logreg | AB | imu | True | 15 | 0.567 | 0.072 | 0.567 |
| 8x4 | logreg | BC | imu | False | 15 | 0.558 | 0.069 | 0.558 |
| 8x4 | logreg | AB | both | True | 15 | 0.548 | 0.056 | 0.548 |
| 8x4 | rf | ABC | both | True | 15 | 0.547 | 0.077 | 0.547 |
| 8x4 | logreg | AB | imu | False | 15 | 0.545 | 0.071 | 0.545 |
| 8x4 | linsvm | ABC | both | True | 15 | 0.542 | 0.066 | 0.542 |
| 8x4 | linsvm | ABC | both | False | 15 | 0.536 | 0.068 | 0.536 |
| 8x4 | logreg | ABC | both | True | 15 | 0.535 | 0.045 | 0.535 |
| 8x4 | logreg | AC | imu | True | 15 | 0.533 | 0.079 | 0.533 |
| 8x4 | logreg | AB | both | False | 15 | 0.532 | 0.048 | 0.532 |
| 8x4 | logreg | ABC | both | False | 15 | 0.530 | 0.049 | 0.530 |

## Number of boards (1, 2 or 3)

Mean accuracy of the best configuration and of all configurations of each level.

| zones | model | best 1 | best 2 | best 3 | mean 1 | mean 2 | mean 3 |
|---|---|---|---|---|---|---|---|
| 16x8 | knn | 0.293 | 0.318 | 0.348 | 0.240 | 0.276 | 0.308 |
| 16x8 | linsvm | 0.267 | 0.398 | 0.458 | 0.189 | 0.294 | 0.362 |
| 16x8 | logreg | 0.184 | 0.242 | 0.258 | 0.123 | 0.182 | 0.214 |
| 16x8 | rf | 0.217 | 0.257 | 0.264 | 0.192 | 0.224 | 0.241 |
| 4x2 | cnn | 0.285 | 0.550 | 0.587 | 0.198 | 0.384 | 0.455 |
| 4x2 | cnn_aug | 0.301 | 0.591 | 0.630 | 0.208 | 0.423 | 0.481 |
| 4x2 | cnn_hybrid | 0.570 | 0.721 | 0.751 | 0.457 | 0.632 | 0.701 |
| 4x2 | knn | 0.502 | 0.587 | 0.635 | 0.423 | 0.501 | 0.536 |
| 4x2 | linsvm | 0.680 | 0.814 | 0.846 | 0.565 | 0.716 | 0.781 |
| 4x2 | logreg | 0.690 | 0.813 | 0.833 | 0.580 | 0.719 | 0.773 |
| 4x2 | rf | 0.607 | 0.843 | 0.855 | 0.531 | 0.691 | 0.753 |
| 4x2 | riemann | 0.600 | 0.795 | 0.791 | 0.486 | 0.667 | 0.731 |
| 8x4 | cnn | 0.043 | 0.129 | 0.196 | 0.029 | 0.064 | 0.107 |
| 8x4 | cnn_aug | 0.036 | 0.125 | 0.213 | 0.026 | 0.063 | 0.113 |
| 8x4 | cnn_hybrid | 0.328 | 0.418 | 0.446 | 0.232 | 0.333 | 0.382 |
| 8x4 | knn | 0.283 | 0.343 | 0.362 | 0.208 | 0.257 | 0.273 |
| 8x4 | linsvm | 0.463 | 0.529 | 0.542 | 0.329 | 0.435 | 0.483 |
| 8x4 | logreg | 0.499 | 0.579 | 0.604 | 0.354 | 0.461 | 0.506 |
| 8x4 | rf | 0.385 | 0.526 | 0.597 | 0.294 | 0.404 | 0.468 |
| 8x4 | riemann | 0.431 | 0.493 | 0.506 | 0.265 | 0.363 | 0.418 |

> Caveat for the zone grid 16x8: each zone is one square, and the two taps of a square fall in different folds. A test tap has its twin in the training set. The result measures the recognition of an already seen square, not the localisation of a tap on an unseen square. Do not compare it with the grids 4x2 and 8x4.

## Sensors (microphone, IMU or both)

Mean accuracy of the best configuration and of all configurations of each level.

| zones | model | best microphone | best imu | best both | mean microphone | mean imu | mean both |
|---|---|---|---|---|---|---|---|
| 16x8 | knn | 0.267 | 0.335 | 0.348 | 0.227 | 0.279 | 0.309 |
| 16x8 | linsvm | 0.296 | 0.358 | 0.458 | 0.215 | 0.264 | 0.355 |
| 16x8 | logreg | 0.188 | 0.217 | 0.258 | 0.136 | 0.162 | 0.217 |
| 16x8 | rf | 0.251 | 0.228 | 0.264 | 0.214 | 0.206 | 0.235 |
| 4x2 | cnn | 0.587 | 0.510 | 0.572 | 0.336 | 0.320 | 0.382 |
| 4x2 | cnn_aug | 0.630 | 0.518 | 0.591 | 0.393 | 0.322 | 0.409 |
| 4x2 | cnn_hybrid | 0.671 | 0.750 | 0.751 | 0.488 | 0.645 | 0.657 |
| 4x2 | knn | 0.457 | 0.635 | 0.597 | 0.382 | 0.544 | 0.533 |
| 4x2 | linsvm | 0.744 | 0.816 | 0.846 | 0.564 | 0.730 | 0.765 |
| 4x2 | logreg | 0.733 | 0.833 | 0.824 | 0.564 | 0.747 | 0.762 |
| 4x2 | rf | 0.819 | 0.841 | 0.855 | 0.588 | 0.674 | 0.715 |
| 4x2 | riemann | 0.728 | 0.795 | 0.791 | 0.512 | 0.679 | 0.696 |
| 8x4 | cnn | 0.196 | 0.139 | 0.160 | 0.054 | 0.057 | 0.076 |
| 8x4 | cnn_aug | 0.213 | 0.118 | 0.196 | 0.065 | 0.048 | 0.075 |
| 8x4 | cnn_hybrid | 0.309 | 0.446 | 0.434 | 0.208 | 0.379 | 0.355 |
| 8x4 | knn | 0.199 | 0.362 | 0.305 | 0.154 | 0.307 | 0.278 |
| 8x4 | linsvm | 0.410 | 0.529 | 0.542 | 0.290 | 0.482 | 0.473 |
| 8x4 | logreg | 0.416 | 0.604 | 0.548 | 0.293 | 0.534 | 0.494 |
| 8x4 | rf | 0.449 | 0.597 | 0.547 | 0.276 | 0.443 | 0.437 |
| 8x4 | riemann | 0.307 | 0.506 | 0.480 | 0.207 | 0.426 | 0.406 |

> Caveat for the zone grid 16x8: each zone is one square, and the two taps of a square fall in different folds. A test tap has its twin in the training set. The result measures the recognition of an already seen square, not the localisation of a tap on an unseen square. Do not compare it with the grids 4x2 and 8x4.

## Time differences between the boards (two boards or more)

Mean accuracy of the best configuration and of all configurations of each level.

| zones | model | best without | best with | mean without | mean with |
|---|---|---|---|---|---|
| 16x8 | knn | 0.335 | 0.348 | 0.278 | 0.290 |
| 16x8 | linsvm | 0.447 | 0.458 | 0.305 | 0.318 |
| 16x8 | logreg | 0.242 | 0.258 | 0.185 | 0.195 |
| 16x8 | rf | 0.264 | 0.257 | 0.227 | 0.230 |
| 4x2 | cnn | 0.511 | 0.587 | 0.324 | 0.479 |
| 4x2 | cnn_aug | 0.559 | 0.630 | 0.363 | 0.511 |
| 4x2 | cnn_hybrid | 0.728 | 0.751 | 0.622 | 0.676 |
| 4x2 | knn | 0.591 | 0.635 | 0.485 | 0.535 |
| 4x2 | linsvm | 0.829 | 0.846 | 0.712 | 0.752 |
| 4x2 | logreg | 0.806 | 0.833 | 0.707 | 0.758 |
| 4x2 | rf | 0.740 | 0.855 | 0.638 | 0.775 |
| 4x2 | riemann | 0.754 | 0.795 | 0.647 | 0.719 |
| 8x4 | cnn | 0.090 | 0.196 | 0.040 | 0.109 |
| 8x4 | cnn_aug | 0.065 | 0.213 | 0.037 | 0.115 |
| 8x4 | cnn_hybrid | 0.429 | 0.446 | 0.327 | 0.363 |
| 8x4 | knn | 0.318 | 0.362 | 0.246 | 0.275 |
| 8x4 | linsvm | 0.536 | 0.542 | 0.440 | 0.455 |
| 8x4 | logreg | 0.590 | 0.604 | 0.460 | 0.485 |
| 8x4 | rf | 0.466 | 0.597 | 0.369 | 0.471 |
| 8x4 | riemann | 0.493 | 0.506 | 0.367 | 0.387 |

> Caveat for the zone grid 16x8: each zone is one square, and the two taps of a square fall in different folds. A test tap has its twin in the training set. The result measures the recognition of an already seen square, not the localisation of a tap on an unseen square. Do not compare it with the grids 4x2 and 8x4.

## Time differences, paired

Same board subset, sensors, model and zone grid, with and without time differences.

| zones | model | pairs | mean_difference | wins |
|---|---|---|---|---|
| 16x8 | knn | 12 | 0.012 | 12 |
| 16x8 | linsvm | 12 | 0.013 | 12 |
| 16x8 | logreg | 12 | 0.010 | 12 |
| 16x8 | rf | 12 | 0.003 | 8 |
| 4x2 | cnn | 12 | 0.156 | 12 |
| 4x2 | cnn_aug | 12 | 0.148 | 12 |
| 4x2 | cnn_hybrid | 12 | 0.053 | 11 |
| 4x2 | knn | 12 | 0.050 | 12 |
| 4x2 | linsvm | 12 | 0.040 | 11 |
| 4x2 | logreg | 12 | 0.051 | 12 |
| 4x2 | rf | 12 | 0.137 | 12 |
| 4x2 | riemann | 12 | 0.073 | 12 |
| 8x4 | cnn | 12 | 0.069 | 12 |
| 8x4 | cnn_aug | 12 | 0.078 | 12 |
| 8x4 | cnn_hybrid | 12 | 0.035 | 11 |
| 8x4 | knn | 12 | 0.028 | 12 |
| 8x4 | linsvm | 12 | 0.015 | 11 |
| 8x4 | logreg | 12 | 0.025 | 12 |
| 8x4 | rf | 12 | 0.102 | 12 |
| 8x4 | riemann | 12 | 0.019 | 10 |

> Caveat for the zone grid 16x8: each zone is one square, and the two taps of a square fall in different folds. A test tap has its twin in the training set. The result measures the recognition of an already seen square, not the localisation of a tap on an unseen square. Do not compare it with the grids 4x2 and 8x4.

## CNN augmentation, paired

Same board subset, sensors, time differences and zone grid, with and without augmentation.

| zones | pairs | mean_difference | wins |
|---|---|---|---|
| 4x2 | 33 | 0.029 | 25 |
| 8x4 | 33 | 0.000 | 13 |

## Learning curve

A training fraction below 1 keeps that share of the tap points of each outer training part. The test folds do not change. `best` is the highest mean accuracy of one configuration and `mean` is the mean over the configurations. All fractions of one zone grid and model use the same configurations. `inner_by_tap` is true where a zone keeps one point: the inner folds then group by tap, so the hyperparameters are chosen with the twin tap of each inner test tap in the inner training part. The outer test folds stay grouped by point, so this bias does not change `best` and `mean`.

The zone grid 16x8 is left out: each zone is one point, so no smaller training set keeps whole points and every zone.

| zones | model | train_fraction | configurations | n_train_mean | best | mean | inner_by_tap |
|---|---|---|---|---|---|---|---|
| 4x2 | cnn | 0.250 | 33 | 52.000 | 0.297 | 0.160 | False |
| 4x2 | cnn | 0.500 | 33 | 102.800 | 0.427 | 0.221 | False |
| 4x2 | cnn | 0.750 | 33 | 152.800 | 0.517 | 0.275 | False |
| 4x2 | cnn | 1.000 | 33 | 204.800 | 0.587 | 0.346 | False |
| 4x2 | cnn_aug | 0.250 | 33 | 52.000 | 0.240 | 0.152 | False |
| 4x2 | cnn_aug | 0.500 | 33 | 102.800 | 0.536 | 0.230 | False |
| 4x2 | cnn_aug | 0.750 | 33 | 152.800 | 0.602 | 0.299 | False |
| 4x2 | cnn_aug | 1.000 | 33 | 204.800 | 0.630 | 0.375 | False |
| 4x2 | cnn_hybrid | 0.250 | 33 | 52.000 | 0.414 | 0.272 | False |
| 4x2 | cnn_hybrid | 0.500 | 33 | 102.800 | 0.623 | 0.446 | False |
| 4x2 | cnn_hybrid | 0.750 | 33 | 152.800 | 0.693 | 0.532 | False |
| 4x2 | cnn_hybrid | 1.000 | 33 | 204.800 | 0.751 | 0.597 | False |
| 4x2 | logreg | 0.250 | 33 | 52.000 | 0.603 | 0.459 | False |
| 4x2 | logreg | 0.500 | 33 | 102.800 | 0.743 | 0.587 | False |
| 4x2 | logreg | 0.750 | 33 | 152.800 | 0.803 | 0.638 | False |
| 4x2 | logreg | 1.000 | 33 | 204.800 | 0.833 | 0.691 | False |
| 4x2 | rf | 0.250 | 33 | 52.000 | 0.626 | 0.455 | False |
| 4x2 | rf | 0.500 | 33 | 102.800 | 0.805 | 0.578 | False |
| 4x2 | rf | 0.750 | 33 | 152.800 | 0.835 | 0.619 | False |
| 4x2 | rf | 1.000 | 33 | 204.800 | 0.855 | 0.659 | False |
| 4x2 | riemann | 0.250 | 33 | 52.000 | 0.576 | 0.432 | False |
| 4x2 | riemann | 0.500 | 33 | 102.800 | 0.725 | 0.555 | False |
| 4x2 | riemann | 0.750 | 33 | 152.800 | 0.763 | 0.593 | False |
| 4x2 | riemann | 1.000 | 33 | 204.800 | 0.795 | 0.629 | False |
| 8x4 | cnn | 0.500 | 33 | 102.533 | 0.056 | 0.037 | False |
| 8x4 | cnn | 0.750 | 33 | 152.933 | 0.103 | 0.046 | False |
| 8x4 | cnn | 1.000 | 33 | 204.800 | 0.196 | 0.062 | False |
| 8x4 | cnn_aug | 0.500 | 33 | 102.533 | 0.057 | 0.036 | False |
| 8x4 | cnn_aug | 0.750 | 33 | 152.933 | 0.095 | 0.039 | False |
| 8x4 | cnn_aug | 1.000 | 33 | 204.800 | 0.213 | 0.062 | False |
| 8x4 | cnn_hybrid | 0.500 | 33 | 102.533 | 0.308 | 0.155 | False |
| 8x4 | cnn_hybrid | 0.750 | 33 | 152.933 | 0.370 | 0.234 | False |
| 8x4 | cnn_hybrid | 1.000 | 33 | 204.800 | 0.446 | 0.314 | False |
| 8x4 | logreg | 0.250 | 33 | 64.000 | 0.368 | 0.251 | True |
| 8x4 | logreg | 0.500 | 33 | 102.533 | 0.415 | 0.299 | False |
| 8x4 | logreg | 0.750 | 33 | 152.933 | 0.532 | 0.375 | False |
| 8x4 | logreg | 1.000 | 33 | 204.800 | 0.604 | 0.440 | False |
| 8x4 | rf | 0.250 | 33 | 64.000 | 0.318 | 0.219 | True |
| 8x4 | rf | 0.500 | 33 | 102.533 | 0.369 | 0.263 | False |
| 8x4 | rf | 0.750 | 33 | 152.933 | 0.474 | 0.337 | False |
| 8x4 | rf | 1.000 | 33 | 204.800 | 0.597 | 0.386 | False |
| 8x4 | riemann | 0.250 | 33 | 64.000 | 0.319 | 0.211 | True |
| 8x4 | riemann | 0.500 | 33 | 102.533 | 0.356 | 0.240 | False |
| 8x4 | riemann | 0.750 | 33 | 152.933 | 0.451 | 0.300 | False |
| 8x4 | riemann | 1.000 | 33 | 204.800 | 0.506 | 0.346 | False |
