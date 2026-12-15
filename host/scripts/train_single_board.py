"""Train the CNN of the single-board firmware (`firmware/inference`).

    uv run --extra cpu python scripts/train_single_board.py --data data/raw \\
        --output ~/.cache/touchwood-scratch/single-board-inference/fit

The model is the `cnn` of the sweep for one board: microphone and IMU, no time differences, 4 x 2
zones, knuckle taps. It trains on all the selected taps of one recording session (`--session`). A part of
these taps, grouped by tap point, stops the training early (`touchwood.sweep.cnn_validation_split`). The
taps of `--extra-training-sessions` join the training taps of every fit. They are never test taps.

The inputs differ from the sweep in one point: the IMU windows and the log-energy are standardised with
the statistics of the training taps, as `standardise` does in `scripts/session_transfer.py`. For each
IMU axis, the statistics are the mean and the root mean square of the centred samples of all windows.
For the log-energy, they are the mean and the standard deviation over the taps. The firmware starts
from these statistics and updates them with every tap.

Files in `--output/final`:

- `fit.pt`, `calibration.npz`, `test.npz`: the fit in the layout of `--save-fits` of the sweep, for
  `scripts/export_torch_cnn.py`. The test taps are all the training taps, so their scores are not an
  accuracy. They are the float reference of `scripts/inference_parity.py`;
- `statistics.json`: the mean and the variance of each channel (6 IMU axes, then the log-energy);
- `windows.npz`: the raw microphone and IMU windows of the test taps (`int16`);
- `taps.json`: the take, the onset, the tap point, the zone and the float scores of each test tap;
- `result.json`: the options and the accuracies.

With `--boards AB`, the script trains the model of the two-board firmware instead: the `cnn` for the
boards A and B with their time difference (the onset of B minus the onset of A on the shared clock, in
milliseconds). Each board has its own statistics, and the time difference is standardised with the mean
and the standard deviation of the training taps (a tap without a shared time gets 0). The files then hold
the values of each board: `statistics.json` has `boards`, `board_statistics` and `time`, `windows.npz`
has `audio_<board>` and `imu_<board>`, and `taps.json` has `onsets` and `time_difference`.

With `--folds N`, the script also runs one cross-validation of N outer folds, grouped by tap point, with
the folds of the sweep. Each fold goes to `--output/fold<k>` in the same layout, with the held-out taps
as test taps and the statistics of its training taps. This gives the accuracy that the final fit cannot
give. `--firmware-statistics FILE` writes the statistics of the final fit as a Rust source file.
"""

import os

# Set one thread per worker before NumPy and PyTorch load.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from touchwood import dataset as recordings
from touchwood import sweep as S

ZONES = (4, 2)
BAND_CM = 10.0
SESSION = "20261208_table1_s2"
CHANNELS = (*(f"imu_{axis}" for axis in range(6)), "loge")


def channel_statistics(inputs: dict[str, np.ndarray], board: str, rows: np.ndarray) -> dict:
    """Mean and variance of each channel over the taps `rows`: 6 IMU axes, then the log-energy."""
    imu = inputs[f"imu_{board}"][rows, 0].astype(np.float64)  # (taps, samples, axes)
    loge = inputs[f"loge_{board}"][rows, 0].astype(np.float64)
    mean = np.append(imu.mean(axis=(0, 1)), loge.mean())
    variance = np.append(imu.var(axis=(0, 1)), loge.var())
    return {
        "channels": list(CHANNELS),
        "taps": len(rows),
        "imu_samples_per_tap": imu.shape[1],
        "mean": mean.tolist(),
        "variance": variance.tolist(),
    }


def standardised(inputs: dict[str, np.ndarray], board: str, statistics: dict) -> dict[str, np.ndarray]:
    """The inputs with the IMU windows and the log-energy standardised. The microphone windows do not change."""
    mean, scale = np.asarray(statistics["mean"]), np.sqrt(np.asarray(statistics["variance"]))
    out = dict(inputs)
    out[f"imu_{board}"] = ((inputs[f"imu_{board}"] - mean[:6]) / scale[:6]).astype(np.float32)
    out[f"loge_{board}"] = ((inputs[f"loge_{board}"] - mean[6]) / scale[6]).astype(np.float32)
    return out


def time_statistics(time: np.ndarray, rows: np.ndarray) -> dict:
    """Mean and variance of each time difference over the taps `rows`. A tap without a time does not count."""
    values = np.asarray(time, dtype=np.float64)[rows]
    with np.errstate(invalid="ignore"):
        mean = np.nan_to_num(np.nanmean(values, axis=0))
        variance = np.nan_to_num(np.nanvar(values, axis=0))
    return {"mean": mean.tolist(), "variance": np.where(variance > 0, variance, 1.0).tolist()}


def standardised_time(time: np.ndarray, statistics: dict) -> np.ndarray:
    """The time differences standardised. A tap without a time gets 0, the mean."""
    mean, scale = np.asarray(statistics["mean"]), np.sqrt(np.asarray(statistics["variance"]))
    return np.nan_to_num((np.asarray(time, dtype=np.float64) - mean) / scale).astype(np.float32)


def accuracies(scores: np.ndarray, rows: np.ndarray, y: np.ndarray, pairs: np.ndarray, outside: np.ndarray) -> dict:
    """Single-tap and double-tap accuracy of the scored rows, for all taps and outside the dead band."""

    def accuracy(keep: np.ndarray, prefix: str) -> dict:
        position = np.full(len(y), -1)
        position[rows[keep]] = np.flatnonzero(keep)
        local = position[pairs]
        local = local[(local >= 0).all(axis=1)]
        single = float((scores[keep].argmax(axis=1) == y[rows[keep]]).mean()) if keep.any() else None
        double = None
        if len(local):
            double = float((scores[local].mean(axis=1).argmax(axis=1) == y[rows[local[:, 0]]]).mean())
        return {
            f"{prefix}single": single,
            f"{prefix}double": double,
            f"{prefix}n_test": int(keep.sum()),
            f"{prefix}n_pairs": len(local),
        }

    return {**accuracy(np.ones(len(rows), dtype=bool), ""), **accuracy(np.isin(rows, outside), "band_")}


class Experiment:
    """The taps of one or more boards and one session, with the raw model inputs of every tap."""

    def __init__(
        self,
        data: Path,
        session: str,
        boards: str | tuple[str, ...],
        extra_sessions: tuple[str, ...] = (),
        conditions: tuple[str, ...] = ("knuckle",),
    ):
        loaded = [recordings.load_recordings(data, session=name) for name in (session, *extra_sessions)]
        raw, labels = S.keep_tap_points(*(loaded[0] if len(loaded) == 1 else S.combine_recordings(loaded)))
        # The operator used a knuckle for every take of session 1 that is recorded as `finger`.
        aliases = {"finger": "knuckle"} if "finger" in set(raw["condition"]) and "knuckle" in conditions else None
        self.dataset = S.Dataset(raw, labels, str(data), conditions=conditions, condition_aliases=aliases)
        self.boards = tuple(boards)
        self.board = "".join(self.boards)
        self.session = session
        self.configuration = S.Configuration(self.boards, "both", len(self.boards) > 1, ZONES, "cnn")
        view = self.dataset.for_configuration(self.configuration)
        in_session = self.dataset.sessions[view.rows] == session
        # `rows` are the taps of the session. `extra` are the taps of the other sessions: training only.
        self.rows, self.extra = view.rows[in_session], view.rows[~in_session]
        self.y, self.point = view.y, self.dataset.point
        # The time differences to the first board in ms, or None for one board.
        self.time = view.differences
        windows = S.crop_windows(self.dataset.raw, self.configuration, np.arange(self.dataset.taps))
        self.inputs = S.cnn_model_inputs(windows, self.configuration, 1.0)
        self.outside = S.outside_band(self.dataset, self.rows, ZONES, BAND_CM)

    def statistics(self, train: np.ndarray) -> dict:
        """The statistics of the training taps: the format of one board, or one entry for each board."""
        if len(self.boards) == 1:
            return channel_statistics(self.inputs, self.board, train)
        return {
            "boards": list(self.boards),
            "taps": len(train),
            "board_statistics": {board: channel_statistics(self.inputs, board, train) for board in self.boards},
            "time": time_statistics(self.time, train),
        }

    def standardised(self, statistics: dict) -> dict[str, np.ndarray]:
        if len(self.boards) == 1:
            return standardised(self.inputs, self.board, statistics)
        inputs = self.inputs
        for board in self.boards:
            inputs = standardised(inputs, board, statistics["board_statistics"][board])
        inputs["time"] = standardised_time(self.time, statistics["time"])
        return inputs

    def fit(self, train: np.ndarray, test: np.ndarray, seed: int, width: float, learning_rate: float, epochs: int):
        from touchwood import torch_cnn

        statistics = self.statistics(train)
        inputs = self.standardised(statistics)
        split = SimpleNamespace(y=self.y, groups=self.point)
        fit_rows, validation_rows = S.cnn_validation_split(split, train, seed)
        result = torch_cnn.fit_cnn(
            inputs,
            fit_rows,
            validation_rows,
            self.y[fit_rows],
            self.y[validation_rows],
            np.arange(ZONES[0] * ZONES[1]),
            boards=self.boards,
            sensors="both",
            seed=seed,
            width=width,
            learning_rate=learning_rate,
            n_zones=ZONES[0] * ZONES[1],
            epochs=epochs,
        )
        return result, inputs, statistics, fit_rows, result.predict(inputs, test)

    def raw_windows(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        """The raw windows of the rows: the keys of one board, or `audio_<board>` and `imu_<board>`."""
        raw = self.dataset.raw
        if len(self.boards) == 1:
            return {
                "audio": raw[f"audio_{self.board}"][rows].astype(np.int16),
                "imu": raw[f"imu_{self.board}"][rows].astype(np.int16),
            }
        windows = {}
        for board in self.boards:
            windows[f"audio_{board}"] = raw[f"audio_{board}"][rows].astype(np.int16)
            windows[f"imu_{board}"] = raw[f"imu_{board}"][rows].astype(np.int16)
        return windows

    def tap_identities(self, rows: np.ndarray, scores: np.ndarray) -> dict:
        raw = self.dataset.raw
        identities = {
            "session": self.session,
            "board": self.board,
            "take_label": raw["take_label"][rows].tolist(),
            "take_stamp": raw["take_stamp"][rows].tolist(),
            "tap": raw["tap_number"][rows].tolist(),
            "tap_pair": raw["tap_pair"][rows].tolist(),
            "onset": raw[f"onset_{self.boards[-1]}"][rows].tolist(),
            "point": [self.dataset.labels[index] for index in self.point[rows]],
            "zone": self.y[rows].tolist(),
            "outside_band": np.isin(rows, self.outside).tolist(),
            "scores": np.round(scores, 6).tolist(),
        }
        if len(self.boards) > 1:
            identities["boards"] = list(self.boards)
            identities["onsets"] = {board: raw[f"onset_{board}"][rows].tolist() for board in self.boards}
            # NaN (no shared time) is stored as null.
            identities["time_difference"] = [
                [None if np.isnan(value) else float(value) for value in row] for row in self.time[rows]
            ]
        return identities


_EXPERIMENT: Experiment | None = None


def run_fit(task: dict) -> dict:
    """Train one fit, save it for the export, and return its result."""
    from touchwood.torch_export import save_export_inputs

    experiment = _EXPERIMENT
    train, test, directory = task["train"], task["test"], Path(task["directory"])
    result, inputs, statistics, fit_rows, scores = experiment.fit(
        train, test, task["seed"], task["width"], task["learning_rate"], task["epochs"]
    )
    save_export_inputs(result, inputs, fit_rows, test, directory, reference_operators=False)
    np.savez(directory / "windows.npz", **experiment.raw_windows(test))
    (directory / "statistics.json").write_text(json.dumps(statistics, indent=2) + "\n")
    (directory / "taps.json").write_text(json.dumps(experiment.tap_identities(test, scores)) + "\n")
    summary = {
        "name": task["name"],
        "board": experiment.board,
        "session": experiment.session,
        "extra_training_sessions": task["extra_sessions"],
        "width": task["width"],
        "learning_rate": task["learning_rate"],
        "seed": task["seed"],
        "n_train": len(train),
        "n_fit": len(fit_rows),
        "epochs": result.epochs,
        "best_epoch": result.best_epoch,
        "validation_accuracy": result.validation_accuracy,
        "test_is_training_data": task["in_sample"],
        **accuracies(scores, test, experiment.y, experiment.dataset.pairs, experiment.outside),
    }
    (directory / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def rust_statistics(statistics: dict, summary: dict) -> str:
    """The statistics of the final fit as a Rust source file for the firmware."""

    def array(values, indent: str = "") -> str:
        return "[\n" + "".join(f"{indent}    {float(value)!r},\n" for value in values) + f"{indent}]"

    sessions = ", ".join([summary["session"], *summary["extra_training_sessions"]])
    header = (
        "//! Statistics of the training taps. `host/scripts/train_single_board.py` writes this file.\n"
        "//!\n"
        f"//! {'Boards' if 'boards' in statistics else 'Board'} {summary['board']}, session {sessions}, "
        f"{statistics['taps']} taps, "
        f"width {summary['width']:g}, seed {summary['seed']}.\n"
        "//! Channels: the 6 IMU axes in raw LSB (accelerometer X, Y, Z, gyroscope X, Y, Z), then the\n"
        "//! log-energy of the microphone window.\n"
    )
    if "boards" not in statistics:
        return header + (
            "\n"
            f"pub const TRAINING_MEAN: [f64; {len(CHANNELS)}] = {array(statistics['mean'])};\n"
            f"pub const TRAINING_VARIANCE: [f64; {len(CHANNELS)}] = {array(statistics['variance'])};\n"
        )
    boards = statistics["boards"]

    def table(key: str) -> str:
        rows = "".join(f"    {array(statistics['board_statistics'][board][key], '    ')},\n" for board in boards)
        return f"[\n{rows}]"

    return header + (
        f"//! One row for each board, in the order of the model: {', '.join(boards)}. The time difference is the\n"
        "//! onset of each later board minus the onset of the first board on the shared clock, in milliseconds.\n"
        "\n"
        f"pub const BOARDS: usize = {len(boards)};\n"
        f"pub const TRAINING_MEAN: [[f64; {len(CHANNELS)}]; BOARDS] = {table('mean')};\n"
        f"pub const TRAINING_VARIANCE: [[f64; {len(CHANNELS)}]; BOARDS] = {table('variance')};\n"
        f"pub const TIME_MEAN: [f64; BOARDS - 1] = {array(statistics['time']['mean'])};\n"
        f"pub const TIME_VARIANCE: [f64; BOARDS - 1] = {array(statistics['time']['variance'])};\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session", default=SESSION, help="session of the test taps and of the folds")
    parser.add_argument(
        "--extra-training-sessions",
        type=lambda text: tuple(name for name in text.split(",") if name),
        default=(),
        help="sessions whose taps join the training taps of every fit, separated by commas",
    )
    parser.add_argument(
        "--conditions",
        type=lambda text: tuple(text.split(",")),
        default=("knuckle",),
        help="tap conditions of `takes.csv` to use, separated by commas (default knuckle)",
    )
    parser.add_argument("--board", default="B", help="the board of the single-board model")
    parser.add_argument("--boards", help="boards of a model with time differences, in model order (for example AB)")
    parser.add_argument("--width", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=S.CNN_EPOCHS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=0, help="outer folds of the cross-validation (default: none)")
    parser.add_argument("--workers", type=int, default=1, help="fits that run at the same time")
    parser.add_argument("--firmware-statistics", type=Path, help="write the statistics of the final fit to this file")
    arguments = parser.parse_args(argv)

    global _EXPERIMENT  # the forked workers read the loaded data
    boards = tuple(arguments.boards or arguments.board)
    _EXPERIMENT = experiment = Experiment(
        arguments.data, arguments.session, boards, arguments.extra_training_sessions, arguments.conditions
    )
    rows, extra = experiment.rows, experiment.extra
    print(
        f"{len(rows)} taps of board {experiment.board} in {arguments.session}, {len(extra)} taps in other sessions",
        flush=True,
    )
    options = {
        "extra_sessions": list(arguments.extra_training_sessions),
        "seed": arguments.seed,
        "width": arguments.width,
        "learning_rate": arguments.learning_rate,
        "epochs": arguments.epochs,
    }
    tasks = [
        {
            "name": "final",
            "train": np.concatenate([rows, extra]),
            "test": rows,
            "in_sample": True,
            "directory": str(arguments.output / "final"),
            **options,
        }
    ]
    if arguments.folds:
        folds = S.make_folds(experiment.y[rows], experiment.point[rows], arguments.folds, arguments.seed)
        for fold, (train, test) in enumerate(folds):
            tasks.append(
                {
                    "name": f"fold{fold}",
                    "train": np.concatenate([rows[train], extra]),
                    "test": rows[test],
                    "in_sample": False,
                    "directory": str(arguments.output / f"fold{fold}"),
                    **options,
                }
            )
    with ProcessPoolExecutor(arguments.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        summaries = list(pool.map(run_fit, tasks))
    for summary in summaries:
        print(json.dumps(summary), flush=True)
    held_out = [summary for summary in summaries if not summary["test_is_training_data"]]
    if held_out:
        mean = {
            key: float(np.mean([summary[key] for summary in held_out]))
            for key in ("single", "double", "band_single", "band_double")
        }
        (arguments.output / "cross_validation.json").write_text(
            json.dumps({"folds": len(held_out), "mean": mean, "units": held_out}, indent=2) + "\n"
        )
        print("cross-validation mean: " + ", ".join(f"{key} {100 * value:.1f} %" for key, value in mean.items()))
    if arguments.firmware_statistics:
        statistics = json.loads((arguments.output / "final" / "statistics.json").read_text())
        arguments.firmware_statistics.write_text(rust_statistics(statistics, summaries[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
