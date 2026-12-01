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
<<<<<<< ours
| `src/touchwood/sync.py` | Time synchronisation of the boards from the USB start-of-frame packets: clock fit per board and take, shared time of any sample, alignment of the boards |
| `src/touchwood/taps.py` | Energy-based tap onset detection, windowing, and matching of the same taps seen by one to three boards |
| `src/touchwood/dataset.py` | Recordings → tap dataset (with a board subset), points → zones (`merge_points`), synthetic stand-in, and `prepare()`, the input normalisation the firmware must reproduce |
=======
| `src/touchwood/sync.py` | Board time synchronisation from USB start-of-frame packets and lower-envelope host-time alignment |
| `src/touchwood/taps.py` | Energy-based tap onset detection, windowing, and matching of the same taps seen by one to four boards |
| `src/touchwood/dataset.py` | Recordings and continuous-take labels → audio and IMU tap dataset, points → zones (`merge_points`), synthetic stand-in, and `prepare()` |
| `scripts/label_sequence.py` | Assign labels and refined onsets to taps in a continuous take |
>>>>>>> theirs
| `src/touchwood/model.py` | Shared encoders + fusion head (small int8 operator set), branch dropout, export helpers |
| `src/touchwood/export.py` | int8 TFLite conversion, operator set check against nanoglia, and a runner on the PC for int8 models |
| `scripts/record.py` | Guided recording from one to three boards at once: random order of points (`--points`) or zones (`--zones`), tap counting, quality checks, session log (`takes.csv`) |
| `scripts/sync_check.py` | Prints the fit residuals of the synchronisation of a take and the time difference of each tap between two boards (validation procedure in the docstring) |
| `scripts/board_layout.py` | Geometric score and search of the board positions under the table |
| `scripts/export_tflite.py` | Keras → int8 `.tflite` checked against nanoglia's operators, written to `firmware/inference/models/` |
| `scripts/tp5_gesture.py` | TP 5 (practical work session 5 of the course): retrains the TP 2 gesture model from `data/tp2/` (or takes the TP 2 files) + test windows for `firmware/gesture`, with the reference probabilities |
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

## TensorFlow notes

`tensorflow-model-optimization` (pruning / clustering, TP3) needs legacy Keras. Set this **before** importing TensorFlow:

```python
import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
```
