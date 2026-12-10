# Confidence rejection on another session

Result folders: run13-standardised-within-s1, run13-standardised-within-s2, run13-standardised-test-s1, run13-standardised-test-s2. Features standardised per session.

All values are percentages. The threshold comes from the out-of-fold scores of the training session. See the header of `scripts/rejection_transfer.py` for the definitions.

## Calibration

No rejection. `training` is the cross-validation of the training session (out-of-fold), `held-out` is the held-out session, and `in session` is the cross-validation of the held-out session alone. `ECE` is the expected calibration error. `AUROC` is the area under the receiver operating characteristic curve of the confidence for correct against wrong items.

### Pairs

| model | test session | items | accuracy training | accuracy held-out | accuracy in session | mean confidence | ECE training | ECE held-out | ECE in session | AUROC held-out | AUROC in session |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logreg | 20261201_table1_s1 | all (384) | 82.3 | 59.1 | 85.7 | 78.1 | 3.8 | 20.1 | 6.2 | 60.1 | 82.9 |
| logreg | 20261201_table1_s1 | outside the band (180) | 98.5 | 75.0 | 97.2 | 79.6 | 3.0 | 13.9 | 7.7 | 55.3 | 97.6 |
| logreg | 20261208_table1_s2 | all (2241) | 85.7 | 50.2 | 82.3 | 55.4 | 6.2 | 5.7 | 3.8 | 66.3 | 80.8 |
| logreg | 20261208_table1_s2 | outside the band (1074) | 97.2 | 58.7 | 98.5 | 60.2 | 7.7 | 4.1 | 3.0 | 68.1 | 81.9 |
| rf | 20261201_table1_s1 | all (384) | 88.1 | 81.0 | 88.8 | 55.2 | 17.6 | 25.7 | 27.3 | 69.9 | 85.4 |
| rf | 20261201_table1_s1 | outside the band (180) | 98.3 | 96.7 | 99.4 | 60.2 | 17.5 | 36.5 | 27.1 | 85.2 | 93.9 |
| rf | 20261208_table1_s2 | all (2241) | 88.8 | 71.0 | 88.1 | 42.5 | 27.3 | 28.6 | 17.6 | 69.7 | 84.4 |
| rf | 20261208_table1_s2 | outside the band (1074) | 99.4 | 86.0 | 98.3 | 46.5 | 27.1 | 39.5 | 17.5 | 75.4 | 96.4 |

### Taps

| model | test session | items | accuracy training | accuracy held-out | accuracy in session | mean confidence | ECE training | ECE held-out | ECE in session | AUROC held-out | AUROC in session |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logreg | 20261201_table1_s1 | all (768) | 80.3 | 56.1 | 82.4 | 82.7 | 8.8 | 26.6 | 5.5 | 64.8 | 77.3 |
| logreg | 20261201_table1_s1 | outside the band (360) | 96.9 | 68.3 | 94.4 | 83.9 | 1.4 | 15.6 | 4.8 | 65.8 | 91.9 |
| logreg | 20261208_table1_s2 | all (4995) | 82.4 | 46.6 | 80.3 | 60.0 | 5.5 | 13.5 | 8.8 | 65.6 | 73.6 |
| logreg | 20261208_table1_s2 | outside the band (2388) | 94.4 | 55.4 | 96.9 | 64.7 | 4.8 | 10.9 | 1.4 | 66.9 | 76.6 |
| rf | 20261201_table1_s1 | all (768) | 83.0 | 77.5 | 85.5 | 56.3 | 12.2 | 21.2 | 22.4 | 70.3 | 81.2 |
| rf | 20261201_table1_s1 | outside the band (360) | 93.8 | 93.9 | 96.9 | 60.5 | 14.2 | 33.4 | 24.2 | 83.8 | 93.8 |
| rf | 20261208_table1_s2 | all (4995) | 85.5 | 65.2 | 83.0 | 43.6 | 22.4 | 21.6 | 12.2 | 67.9 | 80.1 |
| rf | 20261208_table1_s2 | outside the band (2388) | 96.9 | 78.9 | 93.8 | 47.5 | 24.2 | 31.5 | 14.2 | 71.4 | 89.3 |

## Threshold from the training session

`expected` is the accuracy of the kept items in the training session. `real rejection` and `accuracy` are on the held-out session. `own quantile` is the accuracy when the threshold rejects the target share of the held-out confidences instead (no labels needed).

### Pairs

| model | test session | population | target | real rejection | accuracy | expected | own quantile |
|---|---|---:|---:|---:|---:|---:|---:|
| logreg | 20261201_table1_s1 | all | 5.0 | 10.7 | 60.3 | 84.2 | 59.5 |
| logreg | 20261201_table1_s1 | all | 10.0 | 14.1 | 60.0 | 86.3 | 59.8 |
| logreg | 20261201_table1_s1 | all | 20.0 | 33.9 | 65.4 | 89.8 | 61.6 |
| logreg | 20261201_table1_s1 | outside the band | 5.0 | 41.1 | 77.4 | 99.2 | 75.4 |
| logreg | 20261201_table1_s1 | outside the band | 10.0 | 53.3 | 79.8 | 99.4 | 74.7 |
| logreg | 20261201_table1_s1 | outside the band | 20.0 | 65.6 | 77.4 | 99.4 | 76.4 |
| logreg | 20261208_table1_s2 | all | 5.0 | 37.6 | 58.8 | 86.8 | 51.5 |
| logreg | 20261208_table1_s2 | all | 10.0 | 47.6 | 61.1 | 89.0 | 52.8 |
| logreg | 20261208_table1_s2 | all | 20.0 | 64.2 | 65.0 | 92.5 | 54.8 |
| logreg | 20261208_table1_s2 | outside the band | 5.0 | 46.3 | 70.9 | 99.4 | 59.6 |
| logreg | 20261208_table1_s2 | outside the band | 10.0 | 61.7 | 75.7 | 100.0 | 61.2 |
| logreg | 20261208_table1_s2 | outside the band | 20.0 | 81.8 | 83.7 | 100.0 | 63.4 |
| rf | 20261201_table1_s1 | all | 5.0 | 24.0 | 87.7 | 90.0 | 82.4 |
| rf | 20261201_table1_s1 | all | 10.0 | 35.4 | 87.1 | 91.6 | 83.8 |
| rf | 20261201_table1_s1 | all | 20.0 | 48.2 | 88.9 | 93.9 | 87.0 |
| rf | 20261201_table1_s1 | outside the band | 5.0 | 48.3 | 100.0 | 99.4 | 96.5 |
| rf | 20261201_table1_s1 | outside the band | 10.0 | 63.3 | 100.0 | 99.8 | 97.5 |
| rf | 20261201_table1_s1 | outside the band | 20.0 | 77.2 | 100.0 | 100.0 | 98.6 |
| rf | 20261208_table1_s2 | all | 5.0 | 28.2 | 79.0 | 91.2 | 72.7 |
| rf | 20261208_table1_s2 | all | 10.0 | 46.6 | 81.3 | 92.2 | 74.1 |
| rf | 20261208_table1_s2 | all | 20.0 | 67.8 | 85.4 | 94.8 | 76.9 |
| rf | 20261208_table1_s2 | outside the band | 5.0 | 57.6 | 95.6 | 99.4 | 87.5 |
| rf | 20261208_table1_s2 | outside the band | 10.0 | 66.8 | 96.9 | 100.0 | 88.5 |
| rf | 20261208_table1_s2 | outside the band | 20.0 | 84.3 | 99.4 | 100.0 | 90.6 |

### Taps

| model | test session | population | target | real rejection | accuracy | expected | own quantile |
|---|---|---:|---:|---:|---:|---:|---:|
| logreg | 20261201_table1_s1 | all | 5.0 | 10.0 | 59.0 | 82.1 | 58.3 |
| logreg | 20261201_table1_s1 | all | 10.0 | 17.4 | 61.0 | 83.7 | 59.0 |
| logreg | 20261201_table1_s1 | all | 20.0 | 32.4 | 63.0 | 86.2 | 61.2 |
| logreg | 20261201_table1_s1 | outside the band | 5.0 | 30.6 | 74.4 | 98.1 | 70.8 |
| logreg | 20261201_table1_s1 | outside the band | 10.0 | 46.1 | 77.8 | 98.3 | 72.2 |
| logreg | 20261201_table1_s1 | outside the band | 20.0 | 60.6 | 80.3 | 98.6 | 75.3 |
| logreg | 20261208_table1_s2 | all | 5.0 | 35.3 | 54.4 | 84.8 | 47.6 |
| logreg | 20261208_table1_s2 | all | 10.0 | 46.8 | 57.0 | 86.7 | 48.7 |
| logreg | 20261208_table1_s2 | all | 20.0 | 61.6 | 60.9 | 88.9 | 50.7 |
| logreg | 20261208_table1_s2 | outside the band | 5.0 | 41.0 | 65.3 | 97.1 | 56.3 |
| logreg | 20261208_table1_s2 | outside the band | 10.0 | 61.7 | 71.8 | 97.8 | 57.2 |
| logreg | 20261208_table1_s2 | outside the band | 20.0 | 81.5 | 79.9 | 99.0 | 59.3 |
| rf | 20261201_table1_s1 | all | 5.0 | 22.7 | 83.7 | 84.6 | 79.1 |
| rf | 20261201_table1_s1 | all | 10.0 | 31.4 | 85.6 | 86.3 | 81.0 |
| rf | 20261201_table1_s1 | all | 20.0 | 47.3 | 86.4 | 90.0 | 83.3 |
| rf | 20261201_table1_s1 | outside the band | 5.0 | 30.8 | 98.8 | 96.1 | 94.7 |
| rf | 20261201_table1_s1 | outside the band | 10.0 | 49.2 | 100.0 | 97.6 | 96.0 |
| rf | 20261201_table1_s1 | outside the band | 20.0 | 68.9 | 100.0 | 98.4 | 96.9 |
| rf | 20261208_table1_s2 | all | 5.0 | 33.8 | 73.4 | 87.5 | 66.8 |
| rf | 20261208_table1_s2 | all | 10.0 | 48.0 | 77.0 | 89.0 | 68.0 |
| rf | 20261208_table1_s2 | all | 20.0 | 66.6 | 81.4 | 91.7 | 70.2 |
| rf | 20261208_table1_s2 | outside the band | 5.0 | 48.5 | 89.7 | 98.8 | 80.4 |
| rf | 20261208_table1_s2 | outside the band | 10.0 | 65.3 | 91.4 | 99.1 | 81.6 |
| rf | 20261208_table1_s2 | outside the band | 20.0 | 84.4 | 93.8 | 99.3 | 83.6 |

## Pairs in the dead band

The threshold of the pairs outside the band, applied to the band pairs of the held-out session.

| model | test session | target | band pairs rejected | with a wrong zone |
|---|---|---:|---:|---:|
| logreg | 20261201_table1_s1 | 5.0 | 44.6 | 25.5 |
| logreg | 20261201_table1_s1 | 10.0 | 57.4 | 17.6 |
| logreg | 20261201_table1_s1 | 20.0 | 70.1 | 11.3 |
| logreg | 20261208_table1_s2 | 5.0 | 65.1 | 15.9 |
| logreg | 20261208_table1_s2 | 10.0 | 79.6 | 9.1 |
| logreg | 20261208_table1_s2 | 20.0 | 92.4 | 3.3 |
| rf | 20261201_table1_s1 | 5.0 | 67.6 | 7.4 |
| rf | 20261201_table1_s1 | 10.0 | 77.0 | 5.4 |
| rf | 20261201_table1_s1 | 20.0 | 89.7 | 2.0 |
| rf | 20261208_table1_s2 | 5.0 | 80.7 | 6.3 |
| rf | 20261208_table1_s2 | 10.0 | 89.1 | 2.9 |
| rf | 20261208_table1_s2 | 20.0 | 96.3 | 1.6 |

![accuracy against coverage on the held-out session](coverage.png)
