# host

Tools that run on the PC (personal computer): recording, analysis, training and export. This is a [uv](https://docs.astral.sh/uv/) project on Python 3.13 (see §8 of the README at the repository root for why not 3.14+).

```sh
uv sync --extra cpu
uv run jupyter lab
uv run ruff check .
uv run pytest -q
```

Use `--extra cuda` or `--extra mps` in place of `--extra cpu` to get another PyTorch flavour. Pick exactly one. The notebooks use the `.venv` kernel. The tests run on simulated boards, with no hardware.

| Path | What |
|---|---|
| `src/touchwood/protocol.py` | Decoder for the `acquisition` firmware frames (resynchronises on garbage) |
| `src/touchwood/sync.py` | Board time synchronisation from USB start-of-frame packets and lower-envelope host-time alignment |
| `src/touchwood/taps.py` | Energy-based tap onset detection, sample-level onset picking, windowing, and matching of the same taps seen by one to three boards |
| `src/touchwood/live.py` | Live tap detection from the streams of the boards: stream buffers, detector with the 40 dB microphone gate, onset picker, windows, features, and the replay of recorded takes |
| `src/touchwood/dataset.py` | Recordings and continuous-take labels → audio and IMU tap dataset, points → zones (`merge_points`), synthetic stand-in, and `prepare()` |
| `scripts/label_sequence.py` | Assign labels and refined onsets to taps in a continuous take |
| `scripts/gate_analysis.py` | Measure the false and missed taps of the energy detector and of microphone + IMU gates |
| `src/touchwood/model.py` | Shared encoders + fusion head (small int8 operator set), branch dropout, export helpers |
| `src/touchwood/export.py` | int8 TFLite conversion, operator set check against nanoglia, and a runner on the PC for int8 models |
| `scripts/live_demonstration.py` | Live demonstration: trains the rf on session 2, adapts to a new mounting, and shows the zone of each tap in a window (see "Live demonstration") |
| `scripts/record.py` | Guided recording from one to three boards at once: random order of points (`--points`) or zones (`--zones`), tap counting, quality checks, session log (`takes.csv`) |
| `scripts/sync_check.py` | Prints the fit residuals of the synchronisation of a take and the time difference of each tap between two boards (validation procedure in the docstring) |
| `scripts/board_layout.py` | Geometric score and search of the board positions under the table |
| `scripts/export_tflite.py` | Keras → int8 `.tflite` of an untrained stand-in model, checked against nanoglia's operators, written to `~/.cache/touchwood-scratch/export-tflite/` by default. No firmware uses this file |
| `scripts/export_sweep_fits.py` | Int8 accuracy of every CNN fit that a sweep saved (`sweep.py --save-fits`) |
| `scripts/train_single_board.py` | Trains the CNN of the single-board firmware (`firmware/inference`) and writes the statistics of its standardisation |
| `scripts/inference_parity.py`, `inference-check/` | Check that the pipeline source of the firmware gives the host inputs and zones on recorded taps (see below) |
| `scripts/pair_parity.py` | The same check for the two-board firmware: the shared clock, the messages, the match of the taps and the zones (see below) |
| `scripts/pair_relay.py` | Lab: copies the tap messages of the secondary board to the main board of the two-board firmware. It computes nothing |
| `scripts/nanoglia_parity.py`, `nanoglia-check/` | Check that the nanoglia runtime matches LiteRT on an exported fit, part by part (see below) |
| `scripts/board_benchmark.py` | Lab benchmark of the int8 CNN parts on the board (width 1 and 2): expected output checksums from LiteRT (`prepare`), serial reading, checksum check and report (`run`), see `firmware/README.md` |
| `scripts/tp5_gesture.py` | TP 5 (practical work session 5 of the course): retrains the TP 2 gesture model from `data/tp2/` (or takes the TP 2 files) + test windows for `firmware/gesture`, with the reference probabilities |
| `scripts/summarise_sweep.py` | Merges the result files of the model sweep (`scripts/sweep.py`, see `cluster/README.md`) into tables |
| `scripts/rejection_transfer.py` | Applies a confidence rejection threshold from one session to another session (see `RESULTS.md`) |
| `scripts/standardised_scores.py` | Result files with test scores for `rf` and `logreg` on features standardised per session |
| `scripts/plot_learning_curve.py` | Draws the learning curve of a sweep from `learning_curve.csv` |
| `results/` | Model sweep results of each recording session, with the figures |
| `RESULTS.md` | Measured results of all experiments on sessions 1 and 2: models, CNN, double tap, position of the errors, dead band, rejection and transfer on another session |
| `scripts/tflite_ops.py` | List the operators and shapes of `.tflite` files |
| `tests/` | `pytest` tests of the decoder and of the synchronisation, on simulated boards. `tests/test_live.py` also replays session 2 (see "Live demonstration") |
| `notebooks/01_feasibility.ipynb` | Week-1 go / no-go: tap segmentation, plots, k-nearest neighbours (k-NN) / random forest per zone |
| `notebooks/02_training.ipynb` | Joint training of the fusion model, ablations, frozen versus unfrozen calibration, int8 export of the three parts |

## Recording a dataset

Follow **[DATASET.md](DATASET.md)**: setup, tapping protocol, session plan, quality checks. In short:

```sh
uv run python scripts/record.py --session 20261210_table1_s1 --operator alix \
    --ports A=/dev/serial/by-id/...,B=...,C=... --points 16x8 --taps 10 --condition finger
```

## Test a new installation with session 3

Run this command from `host/` after you label the continuous passes. Replace
`20261216_table1_s3` with the folder name under `data/raw/`. Keep sessions 1 and 2
there too. Use a new output directory if you change the recordings or labels.

```sh
uv run --extra cpu python scripts/session_transfer.py --data data/raw \
    --session-three 20261216_table1_s3 --boards ABC,ABCD --draws 1 --workers 4 --cnn-width 2 \
    --output "$HOME/.cache/touchwood-scratch/session-three"
```

Record the calibration points first with
`--points 16x8 --step 4 --offset 1,1 --taps 8` (see section 4.3 of `DATASET.md`).
Keep the take stamps and conditions in `takes.csv`. The analysis treats
`finger` as `knuckle`. It includes repeated calibration takes. It stops before
the first take at another point. It also stops, with a warning, before a
take at a calibration point that holds a complete pair or at most two loaded
taps: such a take is a natural double tap, not a calibration take. Check the
printed stamps.

To set the cutoff manually, use `--last-calibration-stamp HHMMSS` and a new
output directory. This includes all eligible takes up to and including that
time, even if a board set has no tap at the specified time. Each board set
must have taps at all eight calibration points and no other points before
or at the cutoff. The manual cutoff does not check the tap count of the
takes: a double-tap take before the cutoff becomes calibration. The analysis
skips board sets that fail these checks.

The command fits `rf` and `cnn` with time differences. Both board sets use
session 2 for training. ABC also uses sessions 1 and 2 together. Session 1
has no board D. Each source session has its own statistics. Both models give
the labelled calibration taps weight 10.
Allow about 15 minutes on a laptop with four workers for one seed. The time
depends on when training stops. For ten seeds on the cluster, replace the command
through `--data data/raw` with `sbatch cluster/session_transfer.slurm`, omit
`--workers 4` and use `--draws 10` with a new output directory.

Compare the `initial` and `running` rows in `report.md`. Both start with
statistics from the calibration taps. The `initial` rows keep them fixed.
The `running` rows update them after each prediction.

The `all` rows score every later tap. The `inside` and `outside` rows split
these taps at 10 cm from each internal border. The `other_points` rows
exclude later taps at the calibration points from scoring. Those taps still
update the running statistics.

Check the guided pair count. Only complete pairs from `tap_pair` contribute
to double-tap accuracy.
If the guided count is zero, only labelled passes can supply pairs.
`session_three.csv` gives the counts and accuracies for each seed.

## Live demonstration

`scripts/live_demonstration.py` shows the zone of each tap on the 4 x 2 grid in a window, with the boards at their positions, and a log in the terminal. The boards run the `acquisition` firmware. The program reads their serial ports, detects each tap, computes the features and classifies the zone with a random forest (rf). Measurements are in `RESULTS.md`, section "Live demonstration".

How it works:

- The rf is the rf of the sweep. It trains on the knuckle taps of session 2 (`20261208_table1_s2`, 1665 taps with boards A, B and C) with both sensors, the time differences and 4 x 2 zones. The features use the mean and the standard deviation of session 2 (the method `standardise` of `scripts/session_transfer.py`).
- A new mounting is a new domain. The program standardises the features of each tap with the statistics of the new mounting, so that the model does not depend on the gain of the new boards. The first taps give the first statistics.
- `--calibration K` starts the statistics from 8 K taps that the operator makes on known zones. After a calibration, the statistics stay fixed. The update of the statistics with every tap drifts towards the zones that the visitors tap, and a measurement with fixed statistics gave 6 to 7 points more. `--running-statistics` gives the running update with no end instead (see "Online update of the statistics" in `RESULTS.md`).
- Without `--calibration`, the first 8 taps give the statistics and are not classified. Then every tap is classified with the statistics of the taps before it and updates them, with no confidence gate, until the statistics hold 64 taps. After that they stay fixed.
- `--refit` adds the calibration taps to the training taps with weight 10 and fits the models again. The fit runs in a thread. The window shows "refitting", and the taps that the operator makes during the fit are discarded.
- The model file holds one rf for each subset of two or more boards. A board that drops does not stop the demonstration: the model of the remaining boards classifies the taps.
- The window shows the single-tap zone at once. If a second tap comes less than 0.6 s after it, the window shows the double-tap zone (the mean of the two class probabilities). The shade of each zone follows its probability. The log gives the confidence and the latency of each tap.

### Before the session (no boards needed)

Run these commands from `host/`. The model file is `data/live/model_ABC.joblib` (about 36 MB, ignored by git).

```sh
uv sync --extra cpu
uv run python scripts/live_demonstration.py --train --data data/raw --boards ABC
uv run python scripts/live_demonstration.py --train --data data/raw --boards ABCD
uv run python scripts/live_demonstration.py --boards ABC --replay data/raw/20261208_table1_s2/*sequence_pass7*.npz
```

The first `--train` command trains the model of boards A, B and C. It takes about 2 min, with the selection of the hyperparameters. The second one trains the model of four boards. It takes several minutes. Both need session 2 in `data/raw`. `--no-selection` skips the selection of the hyperparameters and trains in about 30 s. `--minimum-boards 3` trains only the model of all boards.

The third command is a rehearsal. The replay feeds the recorded take to the same code as the serial ports, at real-time speed. It opens the window, and it prints the accuracy against the labels at the end. Add `--replay-start S` and `--replay-seconds S` to play a part of the take, `--replay-fast` to play it without waiting, and `--no-display` for the terminal only. The takes of a pass visit the table row by row, so the first taps come from one part of the table. A replay of a pass without calibration therefore has a low accuracy at the start. Use the guided takes (`*_p??_??_*.npz`, random order) with `--warmup-taps 64` for a closer test. To test on takes that the model has not seen, train with `--exclude-take sequence_pass7` (a regular expression on the take label) and replay these takes.

### At the table

1. Fix the boards under the table as in `DATASET.md`, section 2: A (30, 70), B (140, 60), C (50, 10) and D (110, 10), the same orientation, rigid fixing, cables taped. Plug all boards into the same USB bus (same hub, or all into ports of the computer). Close every other program that uses the ports (`record.py`, a notebook).
2. List the ports with `ls -l /dev/serial/by-id/`. Each board has one name that ends with its chip identifier. The boards are borrowed and can change between sessions, so find which board is at which position. Run `uv run python scripts/identify_boards.py`, tap hard three times right above one board, and read the chip identifier of the loudest board. Repeat for each board. Put a sticker with the letter on each board.
3. Set the port variables. Replace the upper-case words `CHIP_A`, `CHIP_B` and `CHIP_C` with the chip identifiers (add `D` for four boards):

   ```sh
   ID=/dev/serial/by-id/usb-touchwood_touchwood_acquisition
   PORTS="A=${ID}_CHIP_A-if00,B=${ID}_CHIP_B-if00,C=${ID}_CHIP_C-if00"
   ```

4. Start the demonstration with the calibration:

   ```sh
   uv run python scripts/live_demonstration.py --boards ABC --calibration 8 --refit --ports "$PORTS" --csv data/live/session.csv
   ```

   Use `--boards ABCD` with the four ports and the model of four boards. The program prints the info frame of each board. Check that each board shows `imu_fs` greater than 0 (a board without IMU gives no usable tap). The first 2 s of a stream are for the start of the detector. Do not tap during this time.
5. Calibration. The window shows a blue dashed border on one zone and the line "Calibration n / 64". Tap near the centre of that zone with a knuckle, and move your knuckle a few centimetres between two taps. The calibration asks for the largest set of boards that deliver data. If a board of this set did not hear the tap, the program says so and waits for the tap again. If a board is missing, the calibration works with the boards that remain. Type `u` and Enter in the terminal to remove the last calibration tap. Type `f` and Enter to finish the calibration with the taps that you have made (with no tap, the statistics start from the first taps). After the last tap, the program fits the models again in a thread (about 40 s with three boards, about 2 min with four), and the window shows "refitting". Wait for the line `the models are fitted again` before you tap: the taps during the fit are discarded.
6. Demonstration. Tap one zone, or double tap it. Tap on the zone, not close to a border between two zones: the system finds the tap within about 10 cm, and a tap that is 5 cm from a border often goes to the other zone (see "Dead band between the zones" in `RESULTS.md`). The statistics are fixed after the calibration, so visitors cannot move them. Without `--calibration`, the first 8 taps (`--warmup-taps`) are not classified: spread them over all zones, and tap in many places until the statistics hold 64 taps.
7. Stop with `q` and Enter, with Ctrl-C, or by closing the window.

Terminal commands:

| Command | Effect |
|---|---|
| `q` | Stop |
| `u` | Remove the last calibration tap |
| `f` | Finish the calibration with the taps that it has |
| `r` | Bring back the statistics of the calibration. Without a calibration, start the statistics again: the next 8 taps are not classified |
| `s` | Print the counters of the detector and the state of the boards |

The log shows, for each tap, the zone, the confidence, the boards that the model used, and the latency in three parts: the wait for the data that the windows need (the IMU window is 100 ms long, so the wait is about 110 ms), the processing of the detector, and the classification. `--csv` adds the same values to a file. A restart of the program adds to the same file and does not write the header again. Keep the log and the file of the session.

### When a board drops

- The disc of the board in the window turns red and the log says `board C: lost`. After 1 s without data, the detector leaves the board out. The model of the remaining boards classifies the next taps, and the log shows which boards it used. Two boards give about 2 points less than three (see "Board count with the dead band" in `RESULTS.md`).
- The program opens the port of a lost board again every 3 s. When the board is back, the log says `board C: back`. The board starts a new stream and takes part again after 2 s.
- If the board does not come back, check its cable and the hub, unplug it and plug it in again. The port name does not change (`/dev/serial/by-id/`). If a board restarts by itself, it also comes back.
- With fewer than two boards, the window shows no result. Check the cables. If the program stops, start it again. The calibration is lost: calibrate again.
- An error in the detector or in the handling of a tap does not stop the program. The log shows the error, the detector empties its buffers, and the boards take part again after 2 s. If the window fails 5 times in a row, the program switches it off and the log goes on.
- `ignored: heard by ...` in the log means that a tap lacked the features of two boards. Check the fixing of the board that does not hear.
- A board is ready after 2 s of audio and 8 sync frames. A board with an old firmware has no sync frames: the window shows "warming up" for this board and it never takes part. Flash the `acquisition` firmware again.
- `warning: no shared clock from the sync frames` means that every board sends sync frames, but the fits of their clocks are not reliable or the clocks do not align, for example because the boards are not on the same USB bus. The time differences then use the host arrival time and the accuracy is much lower. Follow "Check the synchronisation" in `DATASET.md`.
- If the window freezes, the terminal log still works. Close the window and start again with `--no-display`.

### Limits

- The classifier is the rf. The CNN needs the training on the cluster and is not part of the demonstration.
- A tap that is less than 0.25 s after another tap is lost (the refractory period of the detector). Objects that are put down on the table can give false taps (18 in 60 s in the take `noise_objects` of session 2). Speech gives none.
- The program reads the boards through `BoardReader` of `scripts/record.py`. A slow laptop can lose audio blocks: the program then empties the buffers of the board (log line `gap in the block numbers`). A read that returns more than 12 s of audio keeps only the newest 12 s.
- No real board ran this program when it was written. The serial reading, the loss of a board and the window were tested with simulated boards and with replays of session 2 only.

## Compare and export the tap CNN

Run these commands from `host/`. Use one configuration, seed and fold when you save a fit for export.

```sh
destination="$HOME/.cache/touchwood-scratch/parity"
uv run --extra cpu python scripts/cnn_parity.py --data data/raw \
    --configurations ABC-both-notime-8x4-cnn_hybrid --seeds 0 --folds 0 \
    --condition-alias finger=knuckle --conditions knuckle --export-directory "$destination/fit"
PYTHONPATH=src uv run --project firmware-export --group export python scripts/export_torch_cnn.py \
    "$destination/fit" "$destination/export"
```

The comparison uses the sweep folds and reports accuracy and fit time. The export directory
contains the shared encoder for each selected sensor and the head. All parts use batch size
one and int8 inputs and outputs. The head expects the features in board order. For each
board, append the microphone embedding and its log-energy, then the IMU embedding if
selected. Append the time differences and handcrafted features when the fit uses them.
Mean fit time excludes the first fit in each worker. Mean accuracy includes every fit.
Use `--width` and `--learning-rate` to change the parameters of both fits.

The export project has its own environment because the converter and notebook
dependencies require different versions of the same packages. The export command reports
the operators and the agreement with the float predictions on the saved test taps.
It selects up to 500 calibration taps with a fixed seed. Use `--calibration-taps` to
change the limit.

### Int8 accuracy on every fold

One fit does not measure the accuracy of the int8 model. `sweep.py --save-fits DIRECTORY` keeps the final fit of each CNN unit. `scripts/export_sweep_fits.py` exports each of these fits as `export_torch_cnn.py` does, scores its test taps with LiteRT, and writes int8 result files that have the format of the sweep results:

```sh
PYTHONPATH=src uv run --project firmware-export --group export python scripts/export_sweep_fits.py \
    "$fits" "$int8_results" --workers 8
```

Run the sweep and the export on the cluster: see "Saved fits and the int8 export" in `cluster/README.md`.

### nanoglia parity check

Before you flash a fit, check that the nanoglia runtime of the firmware gives the same
outputs as LiteRT on the exported parts. `host/nanoglia-check` is a small std Rust binary.
It is its own Cargo project, outside the `firmware` no_std workspace. The binary loads one
`.tflite` part with the same backend features as the firmware (CMSIS-NN for the int8
operators, the Rust kernels for `RESHAPE`; on the PC, CMSIS-NN compiles its portable C
paths). It reads raw int8 input tensors from a file, runs the part and writes the raw int8
output tensors. It prints the memory the part needs: the graph block, the tensor arena of
one execution context, and the total buffer for both. A fourth argument also dumps the
output tensor of every operator, to find which operator differs.

`scripts/nanoglia_parity.py` runs the check on an exported fit. It quantises the saved test
taps exactly as `predict_int8` does (it reuses the `TFLiteModel` code of `src/touchwood/export.py`),
writes the input of each part to the work directory, runs the Rust binary and compares the
raw int8 outputs with LiteRT. It reports the exact matches, the maximum difference in int8
steps per part, and the agreement of the final zone predictions. Run it in the export
environment. It builds the binary with cargo when the binary is missing.

The LiteRT reference of the script runs the builtin kernels without the XNNPACK delegate
(`OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES`). The export and prediction code uses
the same resolver. The calibration of the quantiser still uses XNNPACK. The default LiteRT interpreter applies the XNNPACK delegate, and the
parity script runs it as a diagnostic. The two interpreters do not round the same way. The
builtin convolutions requantise with two roundings, like TensorFlow Lite Micro and like the
CMSIS-NN kernels of the firmware. XNNPACK requantises with one rounding. The report gives
the zone agreement with the default interpreter in the keys `nanoglia_vs_litert_xnnpack` and
`litert_xnnpack_vs_float`.

```sh
PYTHONPATH=src uv run --project firmware-export --group export python scripts/nanoglia_parity.py \
    "$destination/fit" "$destination/export"
```

Train the fit on the cluster, not on the PC. Rsync a worktree to `~/touchwood-parity` on the
cluster (exclude `.venv`, `.git`, `host/data/raw` and `host/results`), copy the recordings
with `rsync -a ~/touchwood-dev/host/data/raw/ ~/touchwood-parity/host/data/raw/`, create the
environment with `~/.local/bin/uv sync --extra cpu`, and submit one job with
`cluster/cnn_parity.slurm`. The job uses account `m25206`, partition `ar_fin` and QOS
`q_ar_en_cpu`. Check `squeue -u $USER` before you submit: the account allows one running
job. Then copy the fit back with rsync.

```sh
cd ~/touchwood-parity/host
sbatch cluster/cnn_parity.slurm --configurations ABCD-both-time-4x2-cnn --seeds 0 --folds 0 \
    --width 2 --learning-rate 0.01 --conditions knuckle --condition-alias finger=knuckle \
    --export-directory ~/touchwood-parity-fit
```

Result of this check for the deployable fit. Cluster job 3456258 (4 min 25 s) trained
`ABCD-both-time-4x2-cnn` with width 2, learning rate 0.01, seed 0 and fold 0. It scored
75.07 % on the 337 test taps. The export gives three parts: `audio_encoder.tflite` of
36800 bytes, `imu_encoder.tflite` of 8568 bytes and `head.tflite` of 10048 bytes. The
encoders run once per board, so 337 test taps give 1348 encoder runs and 337 head runs.

| Part | Exact int8 values | Max difference | Tensor arena | Graph block | Total arena |
|---|---:|---:|---:|---:|---:|
| `audio_encoder` | 43136 / 43136 | 0 | 25856 B | 4720 B | 30591 B |
| `imu_encoder` | 21568 / 21568 | 0 | 4448 B | 1216 B | 5679 B |
| `head` | 2695 / 2696 | 1 step | 240 B | 1040 B | 1295 B |

Zone predictions on the 337 test taps: nanoglia agrees with LiteRT on 337 taps and with the
float model on 325 taps. LiteRT also agrees with the float model on 325 taps.

nanoglia is bit-exact with the builtin kernels of LiteRT on the two encoders. In the head,
the second `FULLY_CONNECTED` differs by one step on one value. These values are within
0.002 step of a rounding tie, and both runtimes are within one step of the exact rounding.
Thus the builtin `FULLY_CONNECTED` of LiteRT and CMSIS-NN round these near-ties differently.
`SOFTMAX` turns them into one output value that differs by one step. No zone changes.

The default interpreter (XNNPACK) differs from nanoglia. On this fit it changes 1128 of the
43136 output values of the audio encoder and 335 of the 21568 output values of the IMU
encoder by one step, and the zone of 1 tap (336 of 337 agree with nanoglia, 324 agree with
the float model). The difference starts in the first `CONV_2D` / `DEPTHWISE_CONV_2D` and
comes from the requantisation rounding only. Later layers can amplify it. On a width-1 fit
of the run9 sweep (`ABCD-both-time-4x2-cnn`, seed 0, fold 0), one channel of the second
depthwise convolution has a weight of 127 and a requantisation multiplier of 0.21, so one
step at its input gives 26 steps at its output. That fit differs by 2 steps at the output of
the audio encoder and by up to 4 steps after the softmax, and 6 of 337 zones change between
XNNPACK and nanoglia. Against the float model, both agree on 311 taps.

To get the XNNPACK rounding in nanoglia, build `nanoglia-check` with
`--features single-rounding` (the `single-rounding` feature of nanoglia). This build is
bit-exact with the default interpreter on the encoders and on the head of the width-1 fit
above and of the width-2 fit of the same sweep. The firmware does not enable this feature.

To find the operator that differs, `nanoglia_parity.py` writes the raw inputs to
`<export>/nanoglia-work/`. Run `nanoglia-check export/audio_encoder.tflite` on the first 800
bytes of `audio_encoder.input.bin`, with an operator dump directory as fourth argument, and
compare `op-00-*` with the first operator output of a LiteRT interpreter that uses
`experimental_preserve_all_tensors` and
`experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES`. Without
this resolver, the interpreter applies XNNPACK and shows a one-step difference.

The firmware reserves 32 KiB for the three graphs and their contexts (`MEMORY` in
`firmware/inference/src/main.rs`). Its single-board model of width 1 needs 21357 bytes on the
PC kernels. The width-2 four-board audio encoder alone needs 30591 bytes: the reservation
must grow before you flash such a fit. The sizes above come from the portable C kernels of
CMSIS-NN on the PC. The firmware prints its own arena use in its `status` line.

The test runs without the cluster. It skips when cargo is absent.

```sh
PYTHONPATH=src uv run --project firmware-export --group test pytest tests/test_nanoglia_parity.py
```

With the default dependencies, `uv run pytest` skips the tests that require PyTorch.
Run the trainer and export tests from `host/`.

```sh
uv run --extra cpu pytest tests/test_torch_cnn.py
PYTHONPATH=src uv run --project firmware-export --group test pytest tests/test_torch_export.py
```

## Compression experiment

`scripts/compression.py` compares magnitude pruning, weight clustering, removal of audio channels and distillation on the CNN of the boards A, B and C, and of the board B for the distillation. The start of the script gives the variants and the options. The results on session 2 are in [`results/compression/report.md`](results/compression/report.md). The second training alone raises the accuracy. Thus compare the pruned and clustered variants with `finetuned`, and the `channels` variants with `retrained`.

```sh
uv run --extra cpu python scripts/compression.py train --output ~/.cache/touchwood-scratch/compression --workers 5
PYTHONPATH=src uv run --project firmware-export --group export python scripts/compression.py export \
    --output ~/.cache/touchwood-scratch/compression --workers 5
uv run python scripts/compression.py report --output ~/.cache/touchwood-scratch/compression
```

- `train` makes 18 fits for each of the 3 seeds and 5 folds. To check the installation first, add `--seeds 0 --folds 2 --epochs 1` and another output folder.
- The export tools do not support Linux on Arm. Copy the output folder to an x86-64 computer, or run the three steps on the cluster with `cluster/compression.slurm`.
- `report` writes `report.md`: the accuracy, the size of the `.tflite` files and of their zip archive, the share of zeros, and the paired difference to a control.
- The time does not come from this experiment. Pruning and clustering keep the shapes of the layers. Removal of channels changes them, so measure its time with `mise run benchmark`.

## Single-board firmware: model and parity check

`firmware/inference` classifies the taps of one board. Train its model, export it, and check the
firmware pipeline on recorded taps, from `host/`:

```sh
work="$HOME/.cache/touchwood-scratch/single-board"
uv run --extra cpu python scripts/train_single_board.py --data data/raw --output "$work/fit" \
    --folds 5 --workers 6 --firmware-statistics ../firmware/inference/src/pipeline/trained.rs
for fit in "$work"/fit/*/; do
    PYTHONPATH=src uv run --project firmware-export --group export python scripts/export_torch_cnn.py \
        "$fit" "$work/export/$(basename "$fit")"
done
cp "$work"/export/final/*.tflite ../firmware/inference/models/
PYTHONPATH=src uv run --project firmware-export --group export python scripts/inference_parity.py \
    --fits "$work/fit" --exports "$work/export" --data data/raw --work "$work/parity" \
    --cross-session 20261201_table1_s1 --firmware-self-test ../firmware/inference/models
```

- `train_single_board.py` trains the `cnn` of board B (both sensors, no time differences, 4 x 2, width 1)
  on the knuckle taps of session 2. `final` uses all the taps and goes into the firmware. `fold0` to
  `fold4` are one cross-validation for the accuracy. The 6 fits take about 2 minutes on a laptop, and
  the same options give the same `.tflite` files again. `--session` selects another session, and
  `--extra-training-sessions` adds the taps of other sessions to the training taps.
- `inference_parity.py --firmware-self-test ../firmware/inference/models` writes the stored tap of the
  self-test of the firmware (`self_test_windows.bin`, `self_test_expected.bin`) from the `final` fit.
  Write these two files again when the models change. `cargo test` in `inference-check` runs the
  self-test on the PC.
- `trained.rs` holds the mean and the variance of the 6 IMU axes and of the log-energy over the training
  taps. The firmware starts its running standardisation from them. Write it and the three `.tflite`
  files from the same fit.
- `host/inference-check` is a std Rust binary, outside the `firmware` workspace. It compiles the files of
  `firmware/inference/src/pipeline/` with `#[path]`, so it runs the code of the firmware and not a copy.
  `inference_parity.py` gives it the raw windows of the host loader, then whole takes as the board
  receives them, and compares the inputs, the windows and the zones with the host. Its docstring
  describes the report. `RESULTS.md` ("Single-board firmware") has the results.
- The replay of the 44 takes of session 2 for 6 fits takes about 10 minutes. The first run writes the
  stream files (about 80 MB) into `--work`.

Tests. The first command needs cargo. It runs the unit tests of the firmware pipeline on the PC:

```sh
cargo test --release --manifest-path inference-check/Cargo.toml
uv run --extra cpu pytest tests/test_train_single_board.py
PYTHONPATH=src uv run --project firmware-export --group test pytest tests/test_inference_parity.py
```

## Two-board firmware: model and parity check

`firmware/inference` with the role features `pair-main` and `pair-secondary` classifies a tap with the
boards A and B and their time difference (`firmware/README.md`, "inference: two boards find the zone
together"). Train its model, export it, and check the firmware pipeline of both boards on recorded
taps, from `host/`:

```sh
work="$HOME/.cache/touchwood-scratch/pair"
uv run --extra cpu python scripts/train_single_board.py --data data/raw --boards AB --output "$work/fit" \
    --folds 5 --workers 6 --firmware-statistics ../firmware/inference/src/pipeline/trained_pair.rs
for fit in "$work"/fit/*/; do
    PYTHONPATH=src uv run --project firmware-export --group export python scripts/export_torch_cnn.py \
        "$fit" "$work/export/$(basename "$fit")"
done
cp "$work"/export/final/*.tflite ../firmware/inference/models/pair/
PYTHONPATH=src uv run --project firmware-export --group export python scripts/pair_parity.py \
    --fits "$work/fit" --exports "$work/export" --data data/raw --work "$work/parity" \
    --firmware-self-test ../firmware/inference/models/pair
```

- `train_single_board.py --boards AB` trains the `cnn` for the two boards with their time difference (the
  onset of B minus the onset of A on the shared clock, in milliseconds). Each board has its own
  statistics of the IMU axes and of the log-energy. The time difference is standardised with its mean
  and standard deviation over the training taps. `trained_pair.rs` holds all these statistics.
  `--session` and `--extra-training-sessions` work as for one board.
- `pair_parity.py` runs the modes `pair-windows` and `pair` of `host/inference-check`. One process
  runs the firmware code of both boards: the secondary board makes its message, the message goes through
  its text line, and the main board matches it to its own tap and runs the head. The replay gives the
  two boards their microphone blocks with the recorded sync frames, so it also checks the conversion of
  an onset to the shared clock on the board. `RESULTS.md` ("Two-board firmware") has the results.
- `--firmware-self-test` writes the stored taps of the self-tests of the two roles. `cargo test` in
  `inference-check` runs these self-tests on the PC.
- The replay of the 44 takes of session 2 for 6 fits takes about 10 minutes. The first run writes the
  stream files (about 165 MB) into `--work`.

Tests:

```sh
cargo test --release --manifest-path inference-check/Cargo.toml
uv run --extra cpu pytest tests/test_train_single_board.py
PYTHONPATH=src uv run --project firmware-export --group test pytest tests/test_pair_parity.py
```

In the lab, `scripts/pair_relay.py` copies the message lines of the secondary board to the main board
(`firmware/README.md` has the procedure). It needs `pyserial`, which the default environment has.

## TensorFlow notes

`tensorflow-model-optimization` (pruning / clustering, TP3) needs legacy Keras. Set this **before** importing TensorFlow:

```python
import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
```
