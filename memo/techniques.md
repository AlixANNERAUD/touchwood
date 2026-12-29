# Choice of the compression techniques

This text is material for the memo and the presentation. It explains why the project applies, plans or leaves out each technique of the course. The report has 5 pages at most, and its template asks for the methods that the project used. Thus put only the short reasons in the report, and keep the rest for the presentation and the questions. The measurements come from [`host/RESULTS.md`](../host/RESULTS.md) and from the [board report](../host/results/board-benchmark/20261215-171755-0bacce901d24d6ec.md). Update the table when an experiment gives a result.

"Band" means the double taps that are 10 cm or more from the borders between zones. All accuracies are for the grid of 8 zones.

## Summary (one slide)

| Technique | Decision | Main reason |
|---|---|---|
| Small architecture with depthwise-separable convolutions | Applied | The model fits from the start |
| Smaller width | Applied: width 1 | 2.6 times faster than width 2 for the audio encoder. It costs 1.9 points with three boards (0.7 points in the band) |
| int8 post-training quantization | Applied | Mean loss of 0.3 points or less, and integer kernels on the board |
| Second training with a lower learning rate | Tested, not applied yet | +4.4 points in session 2 (int8), at the same cost. A repeat gives 2.0 points (float). On another day, it helps in both directions only with calibration taps |
| Knowledge distillation | Tested, not applied | No clear gain in float: +1.1 points on all taps, -1.7 in the band |
| Structured pruning | Tested, not applied | Worse than the same small model trained from the start with the same training |
| Quantization-aware training | Planned, short control | It can recover 0.3 points on average, not more |
| Energy per inference | Planned, needs a board | It is the main cost of a battery device, and it is not measured |
| Magnitude pruning (unstructured) | Tested, not applied | A smaller compressed file only. The dense kernels also compute the zeros |
| Low-rank factorisation (SVD, singular value decomposition) | Not planned | The dense layers take less than 1 % of the time |
| Weight clustering (weight sharing) | Tested, not applied | A smaller compressed file only, and flash is not a limit |

## The starting point: the model already fits

The single-board firmware uses about 168 KB of the 960 KB of flash. The model is 31 KB of it. The firmware uses about 104 KB of the 256 KB of RAM, with 32 KB reserved for the model. These are the sizes of the build: the complete firmware has not run on a board.

Thus a technique is useful here only if it improves one of these three points:

1. the accuracy at the same cost;
2. the time of an inference, about 81 ms for each tap at width 1;
3. the energy.

A smaller file alone gives nothing to the deployed system. The report still compares the size of the compressed files, because this is the effect that magnitude pruning and weight clustering are made for.

## Applied

**Small architecture.** The encoders are 1D convolutional networks with depthwise-separable blocks. The single-board model has 8 904 weights and biases.

**Smaller width.** The width multiplies the number of channels. Over 6 configurations with 3 or 4 boards, width 1 gives 84.3 % and width 2 gives 84.6 % with double taps. With three boards, the loss is larger. Over the 4 sets of three boards and 10 seeds, width 1 gives 82.8 % and width 2 gives 84.7 %. The difference is 1.9 ± 0.5 points, and 0.7 ± 0.3 points in the band (mean and standard error). The audio encoder takes 71.7 ms at width 1 and 185.5 ms at width 2. Width 0.5 loses 1.6 points, and 1.4 points in the band. A width above 2 gives no gain.

**int8 post-training quantization.** The mean loss is 0.3 points or less, and the largest loss of one configuration is 1.0 point. On the board, the outputs equal the LiteRT reference for 5 fixed inputs of each part.

## Tested

The experiment uses session 2, 3 seeds and 5 folds. All the values of the next table are for the int8 models and double taps. The [compression report](../host/results/compression/report.md) gives all the variants and the paired differences.

| Model, width 1 | All taps / band (%) | Zip (KB) | `.tflite` (KB) |
|---|---|---:|---:|
| Boards A, B and C, one training (reference) | 82.0 / 97.1 | 17.9 | 34.5 |
| Second training, no compression | 86.4 / 99.6 | 17.9 | 34.5 |
| Pruning, 50 % of zeros | 85.4 / 99.2 | 14.8 | 34.5 |
| Pruning, 90 % of zeros | 79.4 / 92.4 | 9.1 | 34.5 |
| 16 shared values for each layer | 84.9 / 98.9 | 14.9 | 34.5 |
| Half of the first channels, removed from the reference | 81.9 / 97.3 | 13.9 | 29.2 |
| Half of the first channels, from the start, two trainings | 85.2 / 99.6 | 13.8 | 29.2 |
| Board B, one training | 78.0 / 93.2 | 15.0 | 31.4 |
| Board B, distilled from the 4-board teacher | 79.0 / 91.5 | 15.0 | 31.4 |

**The control is the main lesson.** Pruning, clustering and the removal of channels train the model again with a lower learning rate. This second training improves the model without any compression. Against the reference, pruning at 50 % seems to give 3.4 points. Against a control with the same second training, it gives no gain: -0.6 points in float, from -2.4 to 0.4 over the seeds.

**Second training.** It keeps the size and the number of operations. In float, the gain on session 2 is 4.7 points in this experiment. In a second cross-validation, with other input scales, it is 2.0 ± 0.7 points. On another day, with standardisation and 8 calibration taps per zone (weight 10), it is 3.6 ± 1.3 and 1.7 ± 0.9 points in the two directions. These standard errors are optimistic, because the repetitions share the same test taps. Without adaptation, it helps in one direction only. See "Second training" in [`host/RESULTS.md`](../host/RESULTS.md).

**Knowledge distillation.** The teacher is the CNN with boards A, B, C and D at width 2. The student is the single-board CNN of the firmware. The teacher of a fold does not see the test points of this fold. In float, the gain is 1.1 points on all taps (-0.2 to 2.8 over the seeds) and -1.7 points in the band (-7.6 to 1.4). The teacher uses the arrival time differences between the boards, and one board cannot measure them. This can explain the result, but the experiment does not prove it.

**Structured pruning.** It removes channels of the first two convolutions of the audio encoder, which take 12.2 ms and 29.8 ms of its 71.7 ms. The same small model, trained two times from the start, is 3.2 points better in float with half of the channels. Its time on a board is not measured.

**Magnitude pruning.** The CMSIS-NN kernels of the firmware are dense: they multiply the zeros too, so no gain in time is expected. The `.tflite` files keep their size, and only the zip archive becomes smaller. At 90 %, some channels were empty, and the first int8 export gave 64.9 % instead of 79.4 %. The weight scale of an empty channel was near 1e-11, so its bias saturated. The export now puts one very small weight in each empty channel.

**Weight clustering.** The zip archive becomes smaller. The firmware must then decompress the weights to RAM before an inference. RAM is less available than flash, and the time does not decrease.

## Planned

**Quantization-aware training.** The mean loss of the post-training quantization is the largest possible mean gain, unless the training itself improves the model. This experiment is a control of that statement. It has a low priority.

**Energy.** It needs a board and a current measurement. The time of an inference does not give the energy, because the microphone and the IMU (inertial measurement unit) run continuously.

## Not planned

**Low-rank factorisation.** It splits a large matrix into two small ones. The dense layers are in the head, which takes 0.5 ms of about 81 ms. The convolutions already use a factorised form in the depthwise-separable blocks. The second convolution is not separable, but structured pruning acts on the same operations.

## What these techniques do not solve

The largest loss comes from a new recording day, not from the size of the model. A CNN with three boards gives 47 to 63 % with double taps on another day without calibration. More sessions and calibration taps are necessary for that. No technique above replaces them.
