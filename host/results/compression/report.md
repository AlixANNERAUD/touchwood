# Compression of the tap CNN

Accuracy in percent with double taps, all taps / outside the dead band. Mean over the seeds and folds.
The gain is the float accuracy minus the one of the control on the same folds: mean and range over the seeds.

| Variant | Boards | Fits | Parameters | Zeros (%) | Float | int8 | `.tflite` (KB) | Zip (KB) | Control | Gain, all taps | Gain, outside the band |
|---|---|---:|---:|---:|---|---|---:|---:|---|---|---|
| `reference` | ABC | 15 | 12104 | 0 | 81.7 / 96.6 | 82.0 / 97.1 | 34.5 | 17.9 |  |  |  |
| `finetuned` | ABC | 15 | 12104 | 0 | 86.4 / 99.4 | 86.4 / 99.6 | 34.5 | 17.9 | reference | +4.7 (+2.2 to +7.0) | +2.8 (+0.3 to +5.1) |
| `pruned-0.5` | ABC | 15 | 12104 | 50 | 85.7 / 99.2 | 85.4 / 99.2 | 34.5 | 14.8 | finetuned | -0.6 (-2.4 to +0.4) | -0.2 (-0.8 to +0.2) |
| `pruned-0.7` | ABC | 15 | 12104 | 70 | 83.5 / 97.9 | 83.8 / 98.1 | 34.5 | 12.4 | finetuned | -2.9 (-5.5 to -0.8) | -1.4 (-3.5 to -0.0) |
| `pruned-0.8` | ABC | 15 | 12104 | 80 | 82.7 / 98.7 | 82.5 / 98.8 | 34.5 | 10.9 | finetuned | -3.6 (-4.6 to -3.1) | -0.7 (-1.2 to +0.2) |
| `pruned-0.9` | ABC | 15 | 12104 | 90 | 79.4 / 92.7 | 79.4 / 92.4 | 34.5 | 9.1 | finetuned | -7.0 (-7.5 to -6.1) | -6.7 (-8.1 to -4.9) |
| `clustered-8` | ABC | 15 | 12104 | 0 | 83.5 / 98.1 | 83.4 / 98.1 | 34.5 | 12.8 | finetuned | -2.9 (-4.6 to -1.7) | -1.3 (-2.8 to +0.0) |
| `clustered-16` | ABC | 15 | 12104 | 0 | 84.8 / 98.6 | 84.9 / 98.9 | 34.5 | 14.9 | finetuned | -1.6 (-2.9 to -0.4) | -0.8 (-1.9 to +0.0) |
| `clustered-32` | ABC | 15 | 12104 | 0 | 84.3 / 98.8 | 84.4 / 99.1 | 34.5 | 16.3 | finetuned | -2.1 (-2.9 to -0.9) | -0.6 (-1.9 to +0.2) |
| `channels-12-24` | ABC | 15 | 10128 | 0 | 82.8 / 98.4 | 83.1 / 98.7 | 31.6 | 15.7 | retrained-12-24 | -1.7 (-2.6 to -0.4) | -0.5 (-1.8 to +1.3) |
| `channels-8-16` | ABC | 15 | 8600 | 0 | 82.0 / 97.1 | 81.9 / 97.3 | 29.2 | 13.9 | retrained-8-16 | -3.2 (-4.3 to -2.5) | -2.2 (-3.0 to -0.9) |
| `scratch-12-24` | ABC | 15 | 10128 | 0 | 82.8 / 97.7 | 82.8 / 97.8 | 31.6 | 15.7 | reference | +1.1 (-1.0 to +2.8) | +1.1 (+0.3 to +1.5) |
| `scratch-8-16` | ABC | 15 | 8600 | 0 | 83.3 / 98.7 | 83.6 / 98.8 | 29.2 | 13.8 | reference | +1.6 (-0.4 to +2.9) | +2.1 (+0.3 to +4.4) |
| `retrained-12-24` | ABC | 15 | 10128 | 0 | 84.4 / 99.0 | 84.8 / 99.3 | 31.6 | 15.7 | scratch-12-24 | +1.6 (-0.7 to +5.5) | +1.3 (-0.4 to +4.0) |
| `retrained-8-16` | ABC | 15 | 8600 | 0 | 85.1 / 99.3 | 85.2 / 99.6 | 29.2 | 13.8 | scratch-8-16 | +1.8 (+0.9 to +3.4) | +0.6 (-0.3 to +1.5) |
| `teacher` | ABCD | 15 | 27864 | 0 | 86.7 / 99.1 | 86.1 / 98.9 | 54.1 | 34.1 |  |  |  |
| `single` | B | 15 | 8904 | 0 | 78.1 / 93.8 | 78.0 / 93.2 | 31.4 | 15.0 |  |  |  |
| `distilled` | B | 15 | 8904 | 0 | 79.3 / 92.1 | 79.0 / 91.5 | 31.4 | 15.0 | single | +1.1 (-0.2 to +2.8) | -1.7 (-7.6 to +1.4) |

Float `.tflite` files of `reference`: 62.5 KB, zip 48.4 KB.

The time on the board is not in this table. Measure it with `mise run benchmark`.
