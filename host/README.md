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
| `src/touchwood/model.py` | Shared encoders + fusion head (small int8 operator set), branch dropout, export helpers |
| `src/touchwood/export.py` | int8 TFLite conversion, operator set check against nanoglia, and a runner on the PC for int8 models |
| `scripts/record.py` | Guided recording from one to three boards at once: random order of points (`--points`) or zones (`--zones`), tap counting, quality checks, session log (`takes.csv`) |
| `scripts/sync_check.py` | Prints the fit residuals of the synchronisation of a take and the time difference of each tap between two boards (validation procedure in the docstring) |
| `scripts/board_layout.py` | Geometric score and search of the board positions under the table |
| `scripts/export_tflite.py` | Keras → int8 `.tflite` checked against nanoglia's operators, written to `firmware/inference/models/` |
| `scripts/tp5_gesture.py` | TP 5 (practical work session 5 of the course): retrains the TP 2 gesture model from `data/tp2/` (or takes the TP 2 files) + test windows for `firmware/gesture`, with the reference probabilities |
| `scripts/summarise_sweep.py` | Merges the result files of the model sweep (`scripts/sweep.py`, see `cluster/README.md`) into tables |
| `scripts/plot_learning_curve.py` | Draws the learning curve of a sweep from `learning_curve.csv` |
| `results/` | Model sweep results of each recording session, with the figures |
| `RESULTS.md` | Measured results of all experiments on sessions 1 and 2: models, CNN, double tap, position of the errors, dead band, session transfer |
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
