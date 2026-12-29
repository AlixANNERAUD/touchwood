# Choice of the compression techniques

This text is material for the memo and the presentation. It explains why the project applies, plans or leaves out each technique of the course. The report has 5 pages at most, and its template asks for the methods that the project used. Thus put only the short reasons in the report, and keep the rest for the presentation and the questions. The measurements come from [`host/RESULTS.md`](../host/RESULTS.md) and from the [board report](../host/results/board-benchmark/20261215-171755-0bacce901d24d6ec.md). Update the table when an experiment gives a result.

"Band" means the double taps that are 10 cm or more from the borders between zones. All accuracies are for the grid of 8 zones.

## Summary (one slide)

| Technique | Decision | Main reason |
|---|---|---|
| Small architecture with depthwise-separable convolutions | Applied | The model fits from the start |
| Smaller width | Applied: width 1 | 2.6 times faster than width 2 for the audio encoder. It costs 1.9 points with three boards (0.7 points in the band) |
| int8 post-training quantization | Applied | Mean loss of 0.3 points or less, and integer kernels on the board |
| Knowledge distillation | Planned, first | One board is about 10 points below four boards in the band |
| Structured pruning | Planned, second | Two convolutions take 59 % of the time of the audio encoder |
| Quantization-aware training | Planned, short control | It can recover 0.3 points on average, not more |
| Energy per inference | Planned, needs a board | It is the main cost of a battery device, and it is not measured |
| Magnitude pruning (unstructured) | Planned for the comparison table | Expected effect: a smaller compressed file, and the same time, because the dense kernels also compute the zeros |
| Low-rank factorisation (SVD, singular value decomposition) | Not planned | The dense layers take less than 1 % of the time |
| Weight clustering (weight sharing) | Planned for the comparison table | Expected effect: a smaller compressed file only, and flash is not a limit |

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

## Planned

**Knowledge distillation.** A large teacher usually helps when the teacher is much better than the student. A wider teacher does not have this advantage here, because a width above 2 gives no gain. A teacher with more boards does: in the band, the CNN gives 99.3 % with four boards and 89.5 % on average with one board.

- Teacher: the CNN with boards A, B, C and D. Student: the single-board CNN of the firmware (board B, width 1).
- The student learns from the zone labels and from the probabilities of the teacher for the same tap.
- Control: the same student without the teacher, on the same folds and with 3 seeds. The teacher of a fold must not see the test points of this fold.
- Limit: the teacher uses the arrival time differences between the boards. One board cannot measure them, so a part of the gap cannot be recovered.

**Structured pruning.** It removes complete channels, so the dense kernels do less work. The first two convolutions take 12.2 ms and 29.8 ms of the 71.7 ms of the audio encoder. Remove channels there first.

- Control: a model with the same number of operations, trained from the start. If this model has the same accuracy, pruning gives nothing more than a smaller width.
- Measure the time again on a board. The number of operations does not give the time.

**Quantization-aware training.** The mean loss of the post-training quantization is the largest possible mean gain, unless the training itself improves the model. This experiment is a control of that statement. It has a low priority.

**Energy.** It needs a board and a current measurement. The time of an inference does not give the energy, because the microphone and the IMU (inertial measurement unit) run continuously.

**Magnitude pruning.** It sets single weights to zero. The CMSIS-NN kernels of the firmware are dense: they multiply the zeros too, so the time does not change. The file becomes smaller only after a compression, and flash is not a limit. The experiment gives the accuracy and the compressed size for several sparsities, and checks on a board that the time does not change.

**Weight clustering.** The weights share a few values, so the file compresses better. The firmware must then decompress the weights to RAM before an inference. RAM is less available than flash, and the time does not decrease. The experiment gives the accuracy and the compressed size for several numbers of clusters.

## Not planned

**Low-rank factorisation.** It splits a large matrix into two small ones. The dense layers are in the head, which takes 0.5 ms of about 81 ms. The convolutions already use a factorised form in the depthwise-separable blocks. The second convolution is not separable, but structured pruning acts on the same operations.

## What these techniques do not solve

The largest loss comes from a new recording day, not from the size of the model. A CNN with three boards gives 47 to 63 % with double taps on another day without calibration. More sessions and calibration taps are necessary for that. No technique above replaces them.
