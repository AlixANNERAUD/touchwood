# Confidence rejection on another session

Result folders: run13-within-s1, run13-within-s2, run13-test-s1, run13-test-s2.

All values are percentages. The threshold comes from the out-of-fold scores of the training session. See the header of `scripts/rejection_transfer.py` for the definitions.

## Calibration

No rejection. `training` is the cross-validation of the training session (out-of-fold), `held-out` is the held-out session, and `in session` is the cross-validation of the held-out session alone. `ECE` is the expected calibration error. `AUROC` is the area under the receiver operating characteristic curve of the confidence for correct against wrong items.

### Pairs

| model | test session | items | accuracy training | accuracy held-out | accuracy in session | mean confidence | ECE training | ECE held-out | ECE in session | AUROC held-out | AUROC in session |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cnn | 20261201_table1_s1 | all (384) | 83.8 | 59.1 | 55.7 | 81.1 | 3.0 | 22.0 | 3.2 | 66.9 | 70.1 |
| cnn | 20261201_table1_s1 | outside the band (180) | 98.0 | 70.6 | 62.8 | 83.1 | 3.8 | 14.5 | 6.1 | 73.4 | 75.3 |
| cnn | 20261208_table1_s2 | all (2241) | 55.7 | 50.3 | 83.8 | 74.8 | 3.2 | 24.5 | 3.0 | 65.4 | 81.5 |
| cnn | 20261208_table1_s2 | outside the band (1074) | 62.8 | 58.8 | 98.0 | 76.1 | 6.1 | 17.3 | 3.8 | 70.3 | 91.5 |
| logreg | 20261201_table1_s1 | all (384) | 82.3 | 35.2 | 85.7 | 79.9 | 3.8 | 44.8 | 6.2 | 62.2 | 82.9 |
| logreg | 20261201_table1_s1 | outside the band (180) | 98.5 | 46.7 | 97.2 | 79.5 | 3.0 | 33.1 | 7.7 | 63.3 | 97.6 |
| logreg | 20261208_table1_s2 | all (2241) | 85.7 | 26.5 | 82.3 | 71.2 | 6.2 | 44.7 | 3.8 | 65.8 | 80.8 |
| logreg | 20261208_table1_s2 | outside the band (1074) | 97.2 | 27.0 | 98.5 | 76.3 | 7.7 | 49.4 | 3.0 | 69.7 | 81.9 |
| rf | 20261201_table1_s1 | all (384) | 87.8 | 67.7 | 88.8 | 44.1 | 17.1 | 23.6 | 27.3 | 68.6 | 85.4 |
| rf | 20261201_table1_s1 | outside the band (180) | 98.2 | 85.0 | 99.4 | 47.5 | 17.2 | 37.5 | 27.1 | 78.1 | 93.9 |
| rf | 20261208_table1_s2 | all (2241) | 88.8 | 51.0 | 87.8 | 44.2 | 27.3 | 7.1 | 17.1 | 74.4 | 85.1 |
| rf | 20261208_table1_s2 | outside the band (1074) | 99.4 | 61.4 | 98.2 | 47.0 | 27.1 | 14.4 | 17.2 | 79.7 | 96.8 |

### Taps

| model | test session | items | accuracy training | accuracy held-out | accuracy in session | mean confidence | ECE training | ECE held-out | ECE in session | AUROC held-out | AUROC in session |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cnn | 20261201_table1_s1 | all (768) | 80.6 | 58.6 | 54.6 | 84.8 | 8.3 | 26.3 | 4.9 | 65.0 | 68.5 |
| cnn | 20261201_table1_s1 | outside the band (360) | 95.8 | 69.4 | 60.8 | 86.9 | 1.2 | 18.7 | 5.8 | 70.5 | 75.4 |
| cnn | 20261208_table1_s2 | all (4995) | 54.6 | 49.2 | 80.6 | 78.4 | 4.9 | 29.2 | 8.3 | 62.1 | 80.5 |
| cnn | 20261208_table1_s2 | outside the band (2388) | 60.8 | 57.1 | 95.8 | 79.7 | 5.8 | 22.6 | 1.2 | 67.0 | 90.6 |
| logreg | 20261201_table1_s1 | all (768) | 80.3 | 34.8 | 82.4 | 83.8 | 8.8 | 49.0 | 5.5 | 64.0 | 77.3 |
| logreg | 20261201_table1_s1 | outside the band (360) | 96.9 | 43.9 | 94.4 | 83.4 | 1.4 | 39.5 | 4.8 | 66.5 | 91.9 |
| logreg | 20261208_table1_s2 | all (4995) | 82.4 | 25.5 | 80.3 | 74.9 | 5.5 | 49.3 | 8.8 | 67.9 | 73.6 |
| logreg | 20261208_table1_s2 | outside the band (2388) | 94.4 | 25.9 | 96.9 | 79.0 | 4.8 | 53.1 | 1.4 | 70.4 | 76.6 |
| rf | 20261201_table1_s1 | all (768) | 83.0 | 66.9 | 85.5 | 44.5 | 12.1 | 22.4 | 22.4 | 67.5 | 81.1 |
| rf | 20261201_table1_s1 | outside the band (360) | 93.8 | 83.9 | 96.9 | 47.7 | 14.1 | 36.2 | 24.2 | 76.2 | 93.8 |
| rf | 20261208_table1_s2 | all (4995) | 85.5 | 49.4 | 83.0 | 45.0 | 22.4 | 5.6 | 12.1 | 71.2 | 80.2 |
| rf | 20261208_table1_s2 | outside the band (2388) | 96.9 | 58.9 | 93.8 | 47.9 | 24.2 | 11.0 | 14.1 | 75.8 | 89.4 |

## Threshold from the training session

`expected` is the accuracy of the kept items in the training session. `real rejection` and `accuracy` are on the held-out session. `own quantile` is the accuracy when the threshold rejects the target share of the held-out confidences instead (no labels needed).

### Pairs

| model | test session | population | target | real rejection | accuracy | expected | own quantile |
|---|---|---:|---:|---:|---:|---:|---:|
| cnn | 20261201_table1_s1 | all | 5.0 | 10.4 | 60.5 | 85.5 | 60.4 |
| cnn | 20261201_table1_s1 | all | 10.0 | 15.9 | 61.3 | 87.1 | 60.6 |
| cnn | 20261201_table1_s1 | all | 20.0 | 26.6 | 64.9 | 90.0 | 62.5 |
| cnn | 20261201_table1_s1 | outside the band | 5.0 | 21.1 | 76.8 | 99.3 | 71.3 |
| cnn | 20261201_table1_s1 | outside the band | 10.0 | 36.1 | 82.6 | 99.6 | 71.0 |
| cnn | 20261201_table1_s1 | outside the band | 20.0 | 52.8 | 85.9 | 99.7 | 76.4 |
| cnn | 20261208_table1_s2 | all | 5.0 | 0.2 | 50.4 | 56.9 | 51.5 |
| cnn | 20261208_table1_s2 | all | 10.0 | 0.4 | 50.5 | 58.3 | 52.9 |
| cnn | 20261208_table1_s2 | all | 20.0 | 1.9 | 50.8 | 59.9 | 55.3 |
| cnn | 20261208_table1_s2 | outside the band | 5.0 | 0.2 | 59.0 | 64.3 | 60.4 |
| cnn | 20261208_table1_s2 | outside the band | 10.0 | 0.5 | 59.1 | 66.0 | 61.9 |
| cnn | 20261208_table1_s2 | outside the band | 20.0 | 1.9 | 59.5 | 68.1 | 65.1 |
| logreg | 20261201_table1_s1 | all | 5.0 | 10.2 | 37.7 | 84.2 | 35.9 |
| logreg | 20261201_table1_s1 | all | 10.0 | 15.6 | 37.3 | 86.3 | 37.7 |
| logreg | 20261201_table1_s1 | all | 20.0 | 28.4 | 37.5 | 89.8 | 35.8 |
| logreg | 20261201_table1_s1 | outside the band | 5.0 | 37.2 | 53.1 | 99.2 | 46.8 |
| logreg | 20261201_table1_s1 | outside the band | 10.0 | 51.7 | 55.2 | 99.4 | 49.1 |
| logreg | 20261201_table1_s1 | outside the band | 20.0 | 63.9 | 58.5 | 99.4 | 50.7 |
| logreg | 20261208_table1_s2 | all | 5.0 | 13.7 | 27.9 | 86.8 | 27.2 |
| logreg | 20261208_table1_s2 | all | 10.0 | 21.7 | 28.5 | 89.0 | 27.8 |
| logreg | 20261208_table1_s2 | all | 20.0 | 36.1 | 30.4 | 92.5 | 28.5 |
| logreg | 20261208_table1_s2 | outside the band | 5.0 | 22.1 | 29.9 | 99.4 | 27.5 |
| logreg | 20261208_table1_s2 | outside the band | 10.0 | 32.0 | 31.4 | 100.0 | 28.0 |
| logreg | 20261208_table1_s2 | outside the band | 20.0 | 49.1 | 36.4 | 100.0 | 29.5 |
| rf | 20261201_table1_s1 | all | 5.0 | 48.2 | 78.4 | 89.9 | 69.0 |
| rf | 20261201_table1_s1 | all | 10.0 | 63.8 | 86.3 | 91.6 | 70.7 |
| rf | 20261201_table1_s1 | all | 20.0 | 78.9 | 85.2 | 93.9 | 73.0 |
| rf | 20261201_table1_s1 | outside the band | 5.0 | 85.6 | 100.0 | 99.4 | 86.5 |
| rf | 20261201_table1_s1 | outside the band | 10.0 | 94.4 | 100.0 | 99.8 | 87.7 |
| rf | 20261201_table1_s1 | outside the band | 20.0 | 95.0 | 100.0 | 100.0 | 88.2 |
| rf | 20261208_table1_s2 | all | 5.0 | 26.6 | 59.3 | 91.2 | 52.9 |
| rf | 20261208_table1_s2 | all | 10.0 | 42.8 | 65.4 | 91.9 | 54.0 |
| rf | 20261208_table1_s2 | all | 20.0 | 62.1 | 75.3 | 94.8 | 57.4 |
| rf | 20261208_table1_s2 | outside the band | 5.0 | 57.4 | 89.7 | 99.4 | 62.6 |
| rf | 20261208_table1_s2 | outside the band | 10.0 | 66.4 | 94.7 | 100.0 | 64.6 |
| rf | 20261208_table1_s2 | outside the band | 20.0 | 78.0 | 97.0 | 100.0 | 68.1 |

### Taps

| model | test session | population | target | real rejection | accuracy | expected | own quantile |
|---|---|---:|---:|---:|---:|---:|---:|
| cnn | 20261201_table1_s1 | all | 5.0 | 9.6 | 60.8 | 82.6 | 59.8 |
| cnn | 20261201_table1_s1 | all | 10.0 | 16.5 | 62.6 | 84.1 | 60.8 |
| cnn | 20261201_table1_s1 | all | 20.0 | 29.0 | 64.4 | 87.6 | 62.7 |
| cnn | 20261201_table1_s1 | outside the band | 5.0 | 19.4 | 74.5 | 97.7 | 70.2 |
| cnn | 20261201_table1_s1 | outside the band | 10.0 | 27.8 | 78.1 | 98.3 | 72.2 |
| cnn | 20261201_table1_s1 | outside the band | 20.0 | 44.2 | 79.1 | 99.1 | 74.7 |
| cnn | 20261208_table1_s2 | all | 5.0 | 0.1 | 49.3 | 55.8 | 50.6 |
| cnn | 20261208_table1_s2 | all | 10.0 | 0.3 | 49.4 | 57.5 | 51.5 |
| cnn | 20261208_table1_s2 | all | 20.0 | 1.3 | 49.5 | 59.4 | 52.9 |
| cnn | 20261208_table1_s2 | outside the band | 5.0 | 0.1 | 57.1 | 62.9 | 59.0 |
| cnn | 20261208_table1_s2 | outside the band | 10.0 | 0.3 | 57.2 | 65.1 | 59.9 |
| cnn | 20261208_table1_s2 | outside the band | 20.0 | 1.1 | 57.4 | 69.1 | 61.9 |
| logreg | 20261201_table1_s1 | all | 5.0 | 12.5 | 36.2 | 82.1 | 35.4 |
| logreg | 20261201_table1_s1 | all | 10.0 | 18.0 | 36.5 | 83.7 | 36.0 |
| logreg | 20261201_table1_s1 | all | 20.0 | 30.1 | 38.2 | 86.2 | 37.0 |
| logreg | 20261201_table1_s1 | outside the band | 5.0 | 31.4 | 51.8 | 98.1 | 44.7 |
| logreg | 20261201_table1_s1 | outside the band | 10.0 | 43.6 | 54.2 | 98.3 | 46.9 |
| logreg | 20261201_table1_s1 | outside the band | 20.0 | 58.9 | 60.1 | 98.6 | 47.2 |
| logreg | 20261208_table1_s2 | all | 5.0 | 12.5 | 27.5 | 84.8 | 26.3 |
| logreg | 20261208_table1_s2 | all | 10.0 | 21.9 | 28.8 | 86.7 | 27.1 |
| logreg | 20261208_table1_s2 | all | 20.0 | 36.0 | 31.0 | 88.9 | 28.5 |
| logreg | 20261208_table1_s2 | outside the band | 5.0 | 18.7 | 28.5 | 97.1 | 26.7 |
| logreg | 20261208_table1_s2 | outside the band | 10.0 | 34.1 | 31.5 | 97.8 | 27.6 |
| logreg | 20261208_table1_s2 | outside the band | 20.0 | 53.6 | 37.3 | 99.0 | 28.4 |
| rf | 20261201_table1_s1 | all | 5.0 | 46.4 | 77.2 | 84.6 | 68.4 |
| rf | 20261201_table1_s1 | all | 10.0 | 59.5 | 80.7 | 86.3 | 69.8 |
| rf | 20261201_table1_s1 | all | 20.0 | 75.5 | 85.1 | 89.8 | 71.5 |
| rf | 20261201_table1_s1 | outside the band | 5.0 | 61.4 | 96.4 | 96.3 | 85.1 |
| rf | 20261201_table1_s1 | outside the band | 10.0 | 80.0 | 100.0 | 97.6 | 86.4 |
| rf | 20261201_table1_s1 | outside the band | 20.0 | 93.9 | 100.0 | 98.4 | 88.2 |
| rf | 20261208_table1_s2 | all | 5.0 | 33.7 | 57.9 | 87.5 | 50.7 |
| rf | 20261208_table1_s2 | all | 10.0 | 45.1 | 62.1 | 89.0 | 52.3 |
| rf | 20261208_table1_s2 | all | 20.0 | 61.5 | 71.4 | 91.7 | 54.5 |
| rf | 20261208_table1_s2 | outside the band | 5.0 | 48.9 | 78.7 | 98.8 | 60.4 |
| rf | 20261208_table1_s2 | outside the band | 10.0 | 62.6 | 85.3 | 99.1 | 62.4 |
| rf | 20261208_table1_s2 | outside the band | 20.0 | 79.5 | 90.6 | 99.3 | 64.6 |

## Pairs in the dead band

The threshold of the pairs outside the band, applied to the band pairs of the held-out session.

| model | test session | target | band pairs rejected | with a wrong zone |
|---|---|---:|---:|---:|
| cnn | 20261201_table1_s1 | 5.0 | 27.0 | 34.8 |
| cnn | 20261201_table1_s1 | 10.0 | 45.6 | 21.6 |
| cnn | 20261201_table1_s1 | 20.0 | 63.2 | 15.2 |
| cnn | 20261208_table1_s2 | 5.0 | 0.2 | 57.4 |
| cnn | 20261208_table1_s2 | 10.0 | 0.3 | 57.2 |
| cnn | 20261208_table1_s2 | 20.0 | 1.4 | 56.5 |
| logreg | 20261201_table1_s1 | 5.0 | 39.7 | 42.2 |
| logreg | 20261201_table1_s1 | 10.0 | 50.0 | 35.3 |
| logreg | 20261201_table1_s1 | 20.0 | 64.7 | 22.5 |
| logreg | 20261208_table1_s2 | 5.0 | 35.6 | 46.5 |
| logreg | 20261208_table1_s2 | 10.0 | 53.1 | 31.2 |
| logreg | 20261208_table1_s2 | 20.0 | 71.0 | 17.1 |
| rf | 20261201_table1_s1 | 5.0 | 92.6 | 2.5 |
| rf | 20261201_table1_s1 | 10.0 | 96.6 | 1.5 |
| rf | 20261201_table1_s1 | 20.0 | 99.0 | 0.0 |
| rf | 20261208_table1_s2 | 5.0 | 69.5 | 12.7 |
| rf | 20261208_table1_s2 | 10.0 | 78.9 | 7.9 |
| rf | 20261208_table1_s2 | 20.0 | 90.8 | 2.7 |

![accuracy against coverage on the held-out session](coverage.png)
