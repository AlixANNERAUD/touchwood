# host

Tools that run on the PC (personal computer): recording, analysis, training and export. This is a [uv](https://docs.astral.sh/uv/) project on Python 3.13 (see §8 of the README at the repository root for why not 3.14+).

```sh
uv sync --extra cpu          # or --extra cuda / --extra mps: PyTorch flavour, pick exactly one
uv run jupyter lab           # notebooks use the .venv kernel
uv run ruff check .
uv run pytest -q            # tests on simulated boards (no hardware)
```

| Path | What |
|---|---|
| `src/touchwood/protocol.py` | Decoder for the `acquisition` firmware frames (resynchronises on garbage) |
| `src/touchwood/sync.py` | Board time synchronisation from USB start-of-frame packets and lower-envelope host-time alignment |
| `src/touchwood/taps.py` | Energy-based tap onset detection, windowing, and matching of the same taps seen by one to three boards |
| `src/touchwood/dataset.py` | Recordings and continuous-take labels → audio and IMU tap dataset, points → zones (`merge_points`), synthetic stand-in, and `prepare()` |
| `scripts/label_sequence.py` | Assign labels and refined onsets to taps in a continuous take |
| `scripts/gate_analysis.py` | Measure the false and missed taps of the energy detector and of microphone + IMU gates |
| `src/touchwood/model.py` | Shared encoders + fusion head (small int8 operator set), branch dropout, export helpers |
| `src/touchwood/export.py` | int8 TFLite conversion, operator set check against nanoglia, and a runner on the PC for int8 models |
| `scripts/record.py` | Guided recording from one to three boards at once: random order of points (`--points`) or zones (`--zones`), tap counting, quality checks, session log (`takes.csv`) |
| `scripts/sync_check.py` | Prints the fit residuals of the synchronisation of a take and the time difference of each tap between two boards (validation procedure in the docstring) |
| `scripts/board_layout.py` | Geometric score and search of the board positions under the table |
| `scripts/export_tflite.py` | Keras → int8 `.tflite` checked against nanoglia's operators, written to `firmware/inference/models/` |
| `scripts/export_sweep_fits.py` | Int8 accuracy of every CNN fit that a sweep saved (`sweep.py --save-fits`) |
| `scripts/nanoglia_parity.py`, `nanoglia-check/` | Check that the nanoglia runtime matches LiteRT on an exported fit, part by part (see below) |
| `scripts/tp5_gesture.py` | TP 5 (practical work session 5 of the course): retrains the TP 2 gesture model from `data/tp2/` (or takes the TP 2 files) + test windows for `firmware/gesture`, with the reference probabilities |
| `scripts/summarise_sweep.py` | Merges the result files of the model sweep (`scripts/sweep.py`, see `cluster/README.md`) into tables |
| `scripts/rejection_transfer.py` | Applies a confidence rejection threshold from one session to another session (see `RESULTS.md`) |
| `scripts/standardised_scores.py` | Result files with test scores for `rf` and `logreg` on features standardised per session |
| `scripts/plot_learning_curve.py` | Draws the learning curve of a sweep from `learning_curve.csv` |
| `results/` | Model sweep results of each recording session, with the figures |
| `RESULTS.md` | Measured results of all experiments on sessions 1 and 2: models, CNN, double tap, position of the errors, dead band, rejection and transfer on another session |
| `scripts/tflite_ops.py` | List the operators and shapes of `.tflite` files |
| `tests/` | `pytest` tests of the decoder and of the synchronisation, on simulated boards |
| `notebooks/01_feasibility.ipynb` | Week-1 go / no-go: tap segmentation, plots, k-nearest neighbours (k-NN) / random forest per zone |
| `notebooks/02_training.ipynb` | Joint training of the fusion model, ablations, frozen versus unfrozen calibration, int8 export of the three parts |

## Recording a dataset

Follow **[DATASET.md](DATASET.md)**: setup, tapping protocol, session plan, quality checks. In short:

```sh
uv run python scripts/record.py --session 20261210_table1_s1 --operator alix \
    --ports A=/dev/serial/by-id/...,B=...,C=... --points 16x8 --taps 10 --condition finger
```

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
environment. It builds the binary with cargo when the binary is missing:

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
| `audio_encoder` | 42008 / 43136 | 1 step | 25856 B | 4720 B | 30591 B |
| `imu_encoder` | 21233 / 21568 | 1 step | 4448 B | 1216 B | 5679 B |
| `head` | 2696 / 2696 | 0 | 240 B | 1040 B | 1295 B |

Zone predictions on the 337 test taps: nanoglia agrees with LiteRT on 336 taps and with the
float model on 325 taps. LiteRT itself agrees with the float model on 324 taps.

nanoglia is not bit-exact with LiteRT on the convolutions. The first `CONV_2D` /
`DEPTHWISE_CONV_2D` already differs: on the first differing tap, 6 of the 12672 output
values of the first depthwise convolution of the audio encoder differ by one int8 step.
In some intermediate tensors of the audio encoder, earlier differences accumulate to 2
steps. At the output of each encoder, the difference is at most 1 step.
`AVERAGE_POOL_2D` adds no difference of its own (its outputs differ only where
a pooled input already differed), `RESHAPE` only copies, and the head
(`FULLY_CONNECTED` then `SOFTMAX`) is bit-exact. LiteRT gives the same outputs with and
without its XNNPACK delegate here. The difference is therefore between the CMSIS-NN int8
convolution and the TFLite reference convolution. One step comes from the requantisation
rounding, which the two libraries do differently. To reproduce on one tap:
`nanoglia_parity.py` writes the raw inputs to `<export>/nanoglia-work/`. Run
`nanoglia-check export/audio_encoder.tflite` on the first 800 bytes of
`audio_encoder.input.bin`, with an operator dump directory as fourth argument, and compare
`op-00-*` with the first operator output of a LiteRT interpreter that uses
`experimental_preserve_all_tensors`.

The firmware reserves 8 KiB for the graph and one context (`MEMORY` in
`firmware/inference/src/main.rs`). The width-2 four-board audio encoder alone needs 30591
bytes on the PC kernels. The reservation must grow before you flash this fit. The sizes
above come from the portable C kernels of CMSIS-NN on the PC. The firmware prints its own
arena use on the serial line at boot.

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

## TensorFlow notes

`tensorflow-model-optimization` (pruning / clustering, TP3) needs legacy Keras. Set this **before** importing TensorFlow:

```python
import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
```
