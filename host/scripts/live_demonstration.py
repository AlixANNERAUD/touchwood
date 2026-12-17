"""Live demonstration: tap on the table, the laptop shows the zone of the 4 x 2 grid.

The boards run the `acquisition` firmware and stream microphone, IMU and sync frames over USB. The
laptop detects each tap (`touchwood.live`), computes the features, and a random forest (`rf`)
classifies the zone. The code of the sweep and of the session-transfer experiment does the training and
the adaptation. Lab procedure: `host/README.md`, section "Live demonstration".

Train once, on the knuckle taps of session 2 (`20261208_table1_s2`), before the session:

    uv run python scripts/live_demonstration.py --train --data data/raw --boards ABC

Run, with the by-id port of each board (`ls -l /dev/serial/by-id/`), with the calibration:

    uv run python scripts/live_demonstration.py --boards ABC --calibration 8 \\
        --ports A=/dev/serial/by-id/...,B=...,C=...

Rehearse without boards, from recorded takes, at real-time speed (or with `--replay-fast`):

    uv run python scripts/live_demonstration.py --boards ABC --replay data/raw/20261208_table1_s2/*sequence_pass7*.npz

Model. The rf of the sweep (`--conditions knuckle`, `finger=knuckle`, 4 x 2 zones, both sensors, time
differences) is fitted on session 2. The features are standardised with the mean and the standard
deviation of session 2, as the method `standardise` of `session_transfer.py` does. The file holds one
model for each subset of two or more boards, so that a board that drops does not stop the demonstration.
The hyperparameters come from the inner folds of the sweep (`select_parameters`) on the complete set of
boards, and the subsets use the same values.

Adaptation to the new mounting (see "Online update of the statistics" in `RESULTS.md`):

1. The first N taps (`--warmup-taps`, default 8) give the statistics of the new domain. They are not
   classified. With `--calibration K`, the operator taps each of the 8 zones K times in random order
   and these 8 K taps are the first taps. With `--refit`, they also join the training taps with weight
   10 (as the "calibration taps" of `session_transfer.py`) and the models are fitted again. The fit runs
   in a thread. The window shows "refitting" and the taps made during the fit are discarded.
2. After a calibration, the statistics stay fixed. The update of the statistics with every tap drifts
   towards the zones that the visitors tap, and a measurement with fixed statistics gave 6 to 7 points more.
   Without a calibration, each tap is standardised with the statistics of the taps before it, classified, and
   then added to the statistics (Welford update, no label, no confidence gate) until the statistics hold
   64 taps. `--running-statistics` updates the statistics with every tap and never stops.
3. The terminal command `r` brings back the statistics of the calibration. The command `f` ends a
   calibration with the taps that it has. The calibration asks for the largest set of boards that
   deliver data, so a board that is missing or has dropped does not block it.

Double tap. A tap less than 0.6 s after another tap that is not yet paired makes a pair with it. The
pair gets the mean of the class probabilities of its two taps. The single result of each tap shows at
once. The double result replaces it when the second tap arrives.

Latency of a tap: the time from the host arrival of the block that holds the onset to the end of the
classification. It has three parts: the wait for the data that the windows need (the IMU window is
100 ms long), the processing of the engine, and the classification.

A board that drops stops delivering data. After 1 s the engine leaves it out, and the model of the
remaining boards classifies the taps. A board that comes back (port opened again every 3 s) starts a new
stream and takes part again after 2 s.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import itertools
import queue
import random
import re
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import numpy as np

from touchwood import live
from touchwood import sweep as S
from touchwood.dataset import load_recordings
from touchwood.features import time_differences

HOST = Path(__file__).resolve().parents[1]
SESSION_TWO = "20261208_table1_s2"
ZONES = (4, 2)
N_ZONES = ZONES[0] * ZONES[1]
TABLE_CM = (160.0, 80.0)
BOARD_POSITIONS = {"A": (30.0, 70.0), "B": (140.0, 60.0), "C": (50.0, 10.0), "D": (110.0, 10.0)}
DOUBLE_TAP_S = 0.6  # two taps closer than this are a double tap
WARMUP_TAPS = 8
STATISTICS_TAPS = 64  # without calibration, the statistics stop at this many taps (see Classifier)
CALIBRATION_WEIGHT = 10.0  # weight of a calibration tap among the training taps
MODEL_FORMAT = 1
DEFAULT_MODEL_DIRECTORY = HOST / "data" / "live"
RECONNECT_S = 3.0  # time between two tries to open the port of a lost board
POLL_S = 0.004  # sleep of the main loop when no data arrived
RESULT_HOLD_S = 3.0  # time that the display keeps the last result

_scripts: dict = {}


def load_script(name: str):
    """Load `scripts/<name>.py` as a module (the scripts directory is not a package)."""
    if name not in _scripts:
        path = Path(__file__).resolve().parent / f"{name}.py"
        specification = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(specification)
        sys.modules[name] = module  # the dataclasses of the script look their module up here
        specification.loader.exec_module(module)
        _scripts[name] = module
    return _scripts[name]


def zone_centre_cm(zone: int) -> tuple[float, float]:
    """Centre (x, y) in cm of a zone. The origin is the far left corner and y goes towards the operator."""
    column, row = zone % ZONES[0], zone // ZONES[0]
    return (column + 0.5) * TABLE_CM[0] / ZONES[0], (row + 0.5) * TABLE_CM[1] / ZONES[1]


def zone_name(zone: int) -> str:
    return f"{zone} (row {zone // ZONES[0]}, column {zone % ZONES[0]})"


# --------------------------------------------------------------------------- features and model


def subsets_of(boards: tuple[str, ...], minimum: int = 2) -> list[tuple[str, ...]]:
    """All subsets of `boards` with at least `minimum` boards, the largest first."""
    return [c for size in range(len(boards), minimum - 1, -1) for c in itertools.combinations(boards, size)]


def feature_vector(boards: tuple[str, ...], audio: dict, imu: dict, times: dict) -> np.ndarray:
    """The columns of `ConfigurationData.matrix` for both sensors and time differences, one row for each tap.

    For each board in order: the microphone features, then the IMU features. Then the time differences
    to the first board (`time_differences`). The arrays of each board have one row for each tap.
    """
    blocks = []
    for board in boards:
        blocks += [np.atleast_2d(audio[board]), np.atleast_2d(imu[board])]
    blocks.append(time_differences({b: np.atleast_1d(times[b]) for b in boards}, boards))
    return np.hstack(blocks)


def tap_arrays(tap: live.Tap, boards: tuple[str, ...]):
    """The features of a tap for `boards`, or None if one board lacks its microphone or IMU features."""
    parts = [tap.boards.get(b) for b in boards]
    if any(p is None or p.audio is None or p.imu is None for p in parts):
        return None
    return (
        {b: p.audio for b, p in zip(boards, parts)},
        {b: p.imu for b, p in zip(boards, parts)},
        {b: p.time_ms for b, p in zip(boards, parts)},
    )


def load_source(root: Path, boards: tuple[str, ...], exclude_takes: tuple[str, ...] = ()) -> dict:
    """Knuckle taps of session 2 (`finger` counts as `knuckle`) with the features of every board.

    `exclude_takes` leaves out the takes whose label matches one of these regular expressions (`re.search`),
    to test on them.
    """
    raw, labels = load_recordings(Path(root), session=SESSION_TWO, boards=boards)
    raw, labels = S.keep_tap_points(raw, labels)
    # The sweep options: knuckle taps, and `finger` counts as `knuckle`. The takes of session 2 carry no
    # `finger` condition (they were corrected to `knuckle`), and `Dataset` rejects an alias without a source.
    aliases = {"finger": "knuckle"} if "finger" in set(raw["condition"]) else {}
    dataset = S.Dataset(raw, labels, source=str(root), conditions=("knuckle",), condition_aliases=aliases)
    configuration = S.Configuration(boards, "both", True, ZONES, "rf")
    data = dataset.for_configuration(configuration)
    rows = data.rows
    if exclude_takes:
        keep = [
            not any(re.search(text, str(label)) for text in exclude_takes) for label in dataset.raw["take_label"][rows]
        ]
        rows = rows[np.asarray(keep, dtype=bool)]
    source = {
        "audio": {b: dataset.audio[b][rows] for b in boards},
        "imu": {b: dataset.imu[b][rows] for b in boards},
        "times": {b: dataset.times[b][rows] for b in boards},
        "y": data.y[rows],
        "point": np.asarray(labels)[dataset.point[rows]],
        "take_label": np.asarray(dataset.raw["take_label"][rows]),
    }
    # The columns of the live features must be those of the sweep.
    matrix = feature_vector(boards, source["audio"], source["imu"], source["times"])
    if not np.allclose(matrix, data.matrix[rows], equal_nan=True):
        raise RuntimeError("the feature columns of live_demonstration.feature_vector differ from the sweep matrix")
    return source


def source_matrix(source: dict, subset: tuple[str, ...]) -> np.ndarray:
    """Features of the source taps for a board subset, standardised with the mean and deviation of the source."""
    matrix = feature_vector(subset, source["audio"], source["imu"], source["times"])
    return load_script("session_transfer").standardise_per_domain(matrix, [np.arange(len(matrix))])


def train_model(
    root: Path,
    boards: tuple[str, ...],
    selection: bool = True,
    seed: int = 0,
    exclude_takes: tuple[str, ...] = (),
    minimum_boards: int = 2,
    log=print,
) -> dict:
    """Fit one rf for each subset of `minimum_boards` or more boards on session 2. Returns the model as a dictionary."""
    transfer = load_script("session_transfer")
    source = load_source(root, boards, exclude_takes)
    log(f"{len(source['y'])} knuckle taps of session 2 with boards {''.join(boards)}")
    y = source["y"]
    point = np.unique(source["point"], return_inverse=True)[1]
    plan = S.Plan()
    full = source_matrix(source, boards)
    if selection:
        view = transfer.feature_view(full, y, point, "rf")
        parameters, accuracy, _, folds = S.select_parameters(view, np.arange(len(y)), seed, plan, point)
        log(f"hyperparameters {parameters}, inner accuracy {accuracy:.3f} on {folds} folds")
    else:
        parameters = S.parameter_combinations("rf", plan)[0]
        log(f"hyperparameters {parameters} (no selection)")
    estimators = {}
    for subset in subsets_of(boards, minimum_boards):
        started = time.perf_counter()
        matrix = full if subset == boards else source_matrix(source, subset)
        estimators["".join(subset)] = transfer.fit_sklearn(matrix, y, "rf", parameters, np.arange(len(y)), seed)
        log(f"fitted {''.join(subset)} in {time.perf_counter() - started:.1f} s")
    return {
        "format": MODEL_FORMAT,
        "boards": tuple(boards),
        "zones": ZONES,
        "session": SESSION_TWO,
        "parameters": parameters,
        "seed": seed,
        "minimum_boards": minimum_boards,
        "source": source,
        "estimators": estimators,
    }


def save_model(model: dict, path: Path) -> None:
    import joblib

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> dict:
    import joblib

    model = joblib.load(path)
    if model.get("format") != MODEL_FORMAT:
        raise ValueError(f"{path}: unknown model format {model.get('format')!r}")
    return model


# --------------------------------------------------------------------------- classification


@dataclass
class Result:
    """The classification of one tap."""

    number: int
    state: str  # "ok", "warm-up" or "ignored"
    host_time: float
    boards: str = ""  # boards of the model that classified the tap
    zone: int | None = None
    confidence: float | None = None
    probabilities: np.ndarray | None = None
    statistics: int = 0  # taps in the statistics before this tap
    wait_s: float = 0.0
    compute_s: float = 0.0
    classify_s: float = 0.0
    level_db: float = 0.0
    message: str = ""
    tap: live.Tap | None = field(default=None, repr=False)

    @property
    def latency_s(self) -> float:
        return self.wait_s + self.compute_s + self.classify_s


@dataclass
class Double:
    """Two taps less than `DOUBLE_TAP_S` apart, with the mean of their class probabilities."""

    first: int
    second: int
    interval_s: float
    zone: int
    confidence: float
    probabilities: np.ndarray


class Classifier:
    """The adapting classifier: standardisation with the statistics of the new mounting, then the rf.

    One statistic (count, mean and sum of squared deviations of each feature, Welford update) belongs to
    each board subset. Every tap that has the boards of a subset is classified with the statistics of the
    taps before it, and then it may update them. A tap is classified by the largest subset whose statistics
    have the first N taps (`warmup`).

    When the statistics stop. The running update drifts towards the zones that the visitors tap, and a
    measurement with fixed statistics gave 6 to 7 points more. So after a calibration the statistics are
    fixed (`frozen`), unless `running` is true. Without a calibration, the statistics update until they hold
    `limit` taps. A subset that has fewer than `warmup` taps always updates.
    """

    def __init__(self, model: dict, warmup: int = WARMUP_TAPS, running: bool = False, limit: int = STATISTICS_TAPS):
        self.transfer = load_script("session_transfer")
        self.model = model
        self.boards = tuple(model["boards"])
        self.warmup = warmup
        self.running = running
        self.limit = limit
        self.frozen = False  # true after a calibration
        self.estimators = dict(model["estimators"])
        self.subsets = {"".join(s): s for s in subsets_of(self.boards, model.get("minimum_boards", 2))}
        self.statistics = {key: None for key in self.subsets}
        self.counts = {key: 0 for key in self.subsets}
        self.pending: Result | None = None
        self.calibrated: tuple[dict, dict] | None = None  # statistics and counts at the end of the calibration
        self._source_cache: dict[str, np.ndarray] = {}

    def _snapshot(self) -> tuple[dict, dict]:
        statistics = {
            key: None
            if value is None
            else self.transfer.RunningStatistics(value.count.copy(), value.mean.copy(), value.m2.copy())
            for key, value in self.statistics.items()
        }
        return statistics, dict(self.counts)

    def clone(self) -> Classifier:
        """An independent copy: the statistics and the pending tap are copied, the fitted models are shared."""
        other = Classifier.__new__(Classifier)
        other.__dict__.update(self.__dict__)
        other.estimators = dict(self.estimators)
        other.statistics, other.counts = self._snapshot()
        other.pending = None
        return other

    def reset_statistics(self) -> None:
        self.statistics = {key: None for key in self.subsets}
        self.counts = {key: 0 for key in self.subsets}
        self.pending = None

    def restart_statistics(self) -> str:
        """The statistics of the calibration come back. Without a calibration, they start from nothing."""
        self.pending = None
        if self.calibrated is None:
            self.reset_statistics()
            return "the statistics start again, the next taps are not classified"
        self.statistics, self.counts = self.calibrated
        self.calibrated = self._snapshot()  # the stored copy stays unchanged
        return "the statistics of the calibration are back"

    @property
    def taps_in_statistics(self) -> int:
        return self.counts["".join(self.boards)]

    def vectors(self, tap: live.Tap) -> dict[str, np.ndarray]:
        """Feature vector of the tap for each subset whose boards all have their features."""
        out = {}
        for key, subset in self.subsets.items():
            arrays = tap_arrays(tap, subset)
            if arrays is not None:
                out[key] = feature_vector(subset, *arrays)[0]
        return out

    def _may_update(self, key: str) -> bool:
        if self.running or self.counts[key] < self.warmup:
            return True
        return not self.frozen and self.counts[key] < self.limit

    def _update(self, key: str, vector: np.ndarray) -> None:
        if self.statistics[key] is None:
            self.statistics[key] = self.transfer.RunningStatistics.empty(1, len(vector))
        count, mean, m2 = self.transfer.tap_statistics(vector[None, None, :])
        self.statistics[key].update(count, mean, m2, np.ones(1))
        self.counts[key] += 1

    def _probabilities(self, key: str, standardised: np.ndarray) -> np.ndarray:
        estimator = self.estimators[key]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values = estimator.predict_proba(standardised[None, :])[0]
        out = np.zeros(N_ZONES)
        out[np.asarray(estimator.classes_, dtype=int)] = values
        return out

    def process(self, tap: live.Tap) -> Result:
        """Classify a tap with the statistics of the earlier taps, then add the tap to the statistics."""
        started = time.perf_counter()
        result = Result(
            tap.number, "ok", tap.host_time, wait_s=tap.wait_s, compute_s=tap.compute_s, level_db=tap.level_db
        )
        result.tap = tap
        vectors = self.vectors(tap)
        if not vectors:
            result.state = "ignored"
            result.message = (
                f"heard by {''.join(sorted(tap.boards))} with microphone and IMU features: "
                f"the model needs at least 2 of {''.join(self.boards)}"
            )
            return result
        ready = [key for key in self.subsets if key in vectors and self.counts[key] >= self.warmup]
        result.statistics = max(self.counts[key] for key in vectors)
        if ready:
            key = ready[0]  # the largest subset
            mean, scale = self.statistics[key].mean_scale()
            probabilities = self._probabilities(key, (vectors[key] - mean[0]) / scale[0])
            result.boards = key
            result.probabilities = probabilities
            result.zone = int(np.argmax(probabilities))
            result.confidence = float(probabilities.max())
        else:
            result.state = "warm-up"
        for key, vector in vectors.items():
            if self._may_update(key):
                self._update(key, vector)
        result.classify_s = time.perf_counter() - started
        return result

    def pair(self, result: Result) -> Double | None:
        """The double tap that this result completes, or None. A result of a pair does not pair again."""
        if result.probabilities is None:
            self.pending = None
            return None
        first = self.pending
        if first is not None and 0.0 < result.host_time - first.host_time < DOUBLE_TAP_S:
            self.pending = None
            mean = (first.probabilities + result.probabilities) / 2
            return Double(
                first.number,
                result.number,
                result.host_time - first.host_time,
                int(np.argmax(mean)),
                float(mean.max()),
                mean,
            )
        self.pending = result
        return None

    def calibrate_statistics(self, entries: list[tuple[int, dict[str, np.ndarray]]]) -> None:
        """Start the statistics from the calibration taps, and keep a copy for `restart_statistics`.

        `entries` holds the zone and the feature vectors (for each subset) of each calibration tap. A subset
        that no calibration tap has starts from nothing.
        """
        self.reset_statistics()
        for key in self.subsets:
            for _, vectors in entries:
                if key in vectors:
                    self._update(key, vectors[key])
        self.frozen = not self.running
        self.calibrated = self._snapshot()

    def refit(self, entries: list[tuple[int, dict[str, np.ndarray]]], log=print) -> dict:
        """Fit the models again with the calibration taps. Returns the new models and changes nothing.

        Each calibration tap, standardised with the statistics of the calibration, joins the training taps
        with weight `CALIBRATION_WEIGHT`. The call takes 40 s to 2 min, so a thread can run it.
        """
        statistics, _ = self.calibrated
        models = {}
        for key, subset in self.subsets.items():
            rows = [(zone, vectors[key]) for zone, vectors in entries if key in vectors]
            if not rows:
                continue
            started = time.perf_counter()
            mean, scale = statistics[key].mean_scale()
            calibration = (np.array([v for _, v in rows]) - mean[0]) / scale[0]
            zones = np.array([z for z, _ in rows])
            if key not in self._source_cache:
                self._source_cache[key] = source_matrix(self.model["source"], subset)
            matrix = np.vstack([self._source_cache[key], calibration])
            y = np.concatenate([self.model["source"]["y"], zones])
            weights = np.concatenate([np.ones(len(self._source_cache[key])), np.full(len(rows), CALIBRATION_WEIGHT)])
            models[key] = self.transfer.fit_sklearn(
                matrix, y, "rf", self.model["parameters"], np.arange(len(y)), self.model["seed"], weights
            )
            log(f"fitted {key} again with {len(rows)} calibration taps in {time.perf_counter() - started:.1f} s")
        return models

    def calibrate(self, entries: list[tuple[int, dict[str, np.ndarray]]], refit: bool, log=print) -> None:
        """`calibrate_statistics`, and with `refit` the new models, in the calling thread."""
        self.calibrate_statistics(entries)
        if refit:
            self.estimators.update(self.refit(entries, log))


class Calibration:
    """The prompts of the calibration: each zone `shots` times, in random order, or zone after zone.

    With `sequential`, the operator taps zone 0 `shots` times, then zone 1, and so on.
    The calibration statistics come from all the calibration taps at the end, so the order does not change them.
    The fit after the calibration (`refit`) reads the taps in their order, so its random forests can differ.
    An early end (`finish`) with `sequential` keeps only the first zones: the statistics then miss the other zones.
    """

    def __init__(self, shots: int, rng: random.Random | None = None, sequential: bool = False):
        rng = rng or random.Random()
        if sequential:
            self.targets = [zone for zone in range(N_ZONES) for _ in range(shots)]
        else:
            self.targets = [zone for _ in range(shots) for zone in rng.sample(range(N_ZONES), N_ZONES)]
        self.entries: list[tuple[int, dict[str, np.ndarray]]] = []

    @property
    def target(self) -> int | None:
        return self.targets[len(self.entries)] if len(self.entries) < len(self.targets) else None

    @property
    def done(self) -> bool:
        return len(self.entries) >= len(self.targets)

    def add(self, vectors: dict[str, np.ndarray]) -> None:
        self.entries.append((self.target, vectors))

    def undo(self) -> None:
        if self.entries:
            self.entries.pop()

    def finish(self) -> None:
        """End the calibration with the taps that it has."""
        self.targets = self.targets[: len(self.entries)]


class Session:
    """The state of the demonstration: classifier, calibration, results and the log.

    `on_tap` takes a tap from the engine and returns its result and the double tap that it completes.
    The display and the terminal log get their text from `report`.

    The fit after a calibration (`refit`) runs in a thread. The loop goes on with the boards and the window.
    The taps that the operator makes during the fit are discarded. `poll` installs the new models when the
    thread ends.
    """

    def __init__(self, classifier: Classifier, calibration: Calibration | None = None, refit: bool = False, log=print):
        self.classifier = classifier
        self.calibration = calibration
        self.refit = refit
        self.log = log
        self.results: list[tuple[Result, Double | None]] = []
        self.take_starts: list[int] = []  # index in `results` of the first result of each replayed take
        self.last_single: Result | None = None
        self.last_double: Double | None = None
        self.live_boards: tuple[str, ...] | None = None  # boards that deliver data now (None: all of the model)
        self.fitting = False
        self.fit_ended = False  # set when a fit ends, read by `take_fit_ended`
        self.discarded = 0  # taps that came during the fit
        self._thread: threading.Thread | None = None
        self._fit_result: tuple[dict | None, Exception | None] = (None, None)

    @property
    def calibrating(self) -> bool:
        return self.calibration is not None and not self.calibration.done

    def start_take(self) -> None:
        """A replayed take starts. Its taps do not pair with the taps of the take before."""
        self.take_starts.append(len(self.results))
        self.classifier.pending = None

    def required_key(self) -> str | None:
        """The largest board subset with a model whose boards all deliver data now."""
        live_boards = set(self.classifier.boards if self.live_boards is None else self.live_boards)
        return next((key for key, subset in self.classifier.subsets.items() if set(subset) <= live_boards), None)

    def prompt(self) -> str:
        if self.fitting:
            return "Fitting the models with the calibration taps (taps are ignored until the fit ends)"
        if self.calibrating:
            zone = self.calibration.target
            x, y = zone_centre_cm(zone)
            return (
                f"Calibration {len(self.calibration.entries) + 1} / {len(self.calibration.targets)}: "
                f"tap the centre of zone {zone_name(zone)}, x = {x:.0f} cm, y = {y:.0f} cm"
            )
        count = self.classifier.taps_in_statistics
        if count < self.classifier.warmup:
            return f"Statistics: tap anywhere on the table, spread over all zones ({count} / {self.classifier.warmup})"
        return ""

    def undo(self) -> None:
        if self.calibrating:
            self.calibration.undo()
            self.log("calibration: last tap removed")

    def finish_calibration(self) -> None:
        """End the calibration with the taps that it has (terminal command `f`)."""
        if not self.calibrating:
            return
        taps = len(self.calibration.entries)
        self.calibration.finish()
        if taps == 0:
            self.log("calibration skipped: the statistics start from the first taps")
            return
        self._end_calibration(f"calibration finished early with {taps} of its taps")

    def on_tap(self, tap: live.Tap) -> tuple[Result, Double | None]:
        if self.fitting:
            self.discarded += 1
            result = Result(tap.number, "discarded", tap.host_time, level_db=tap.level_db, tap=tap)
            result.message = "the models are being fitted"
            self.log(f"tap {tap.number:4d} discarded: {result.message}")
            return result, None
        if self.calibrating:
            result = self._calibration_tap(tap)
            return result, None
        result = self.classifier.process(tap)
        double = self.classifier.pair(result)
        self.results.append((result, double))
        if result.state == "ok":
            self.last_single = result
        if double is not None:
            self.last_double = double
        self.report(result, double)
        return result, double

    def _calibration_tap(self, tap: live.Tap) -> Result:
        vectors = self.classifier.vectors(tap)
        result = Result(tap.number, "calibration", tap.host_time, level_db=tap.level_db, tap=tap)
        key = self.required_key()
        if key is None or key not in vectors:
            result.state = "ignored"
            needed = "none of the models" if key is None else f"the boards {key}"
            result.message = (
                f"heard by {''.join(sorted(tap.boards))}, the calibration needs {needed}: tap again "
                f"(type f and Enter to finish the calibration with the taps that it has)"
            )
            self.log(f"calibration: {result.message}")
            return result
        zone = self.calibration.target
        self.calibration.add(vectors)
        done = len(self.calibration.entries)
        total = len(self.calibration.targets)
        result.zone = zone
        self.log(f"calibration {done}/{total}: zone {zone_name(zone)} recorded, level {tap.level_db:.0f} dB")
        if self.calibration.done:
            self._end_calibration(f"calibration done with {done} taps")
        return result

    def _end_calibration(self, message: str) -> None:
        entries = self.calibration.entries
        self.classifier.calibrate_statistics(entries)
        self.log(f"{message}: the statistics are {'running' if self.classifier.running else 'fixed'} from now on")
        if self.refit:
            self.fitting = True
            self._fit_result = (None, None)
            self._thread = threading.Thread(target=self._fit, args=(list(entries),), daemon=True)
            self._thread.start()

    def _fit(self, entries: list) -> None:
        try:
            self._fit_result = (self.classifier.refit(entries, self.log), None)
        except Exception as error:  # noqa: BLE001 - the demonstration goes on with the models that it has
            self._fit_result = (None, error)

    def take_fit_ended(self) -> bool:
        """True once after a fit has ended: the window then removes its "refitting" message."""
        ended, self.fit_ended = self.fit_ended, False
        return ended

    def poll(self) -> None:
        """Install the models of the fit when the thread has ended."""
        if not self.fitting or self._thread is None or self._thread.is_alive():
            return
        models, error = self._fit_result
        self.fitting = False
        self.fit_ended = True
        if error is not None:
            self.log(f"the fit failed ({type(error).__name__}: {error}): the models of session 2 stay")
        else:
            self.classifier.estimators.update(models)
            self.log(f"the models are fitted again, {self.discarded} taps were discarded during the fit")
        self.discarded = 0

    def report(self, result: Result, double: Double | None) -> None:
        stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        if result.state == "ignored":
            self.log(f"{stamp} tap {result.number:4d} ignored: {result.message}")
            return
        if result.state == "warm-up":
            self.log(
                f"{stamp} tap {result.number:4d} statistics {result.statistics + 1}/{self.classifier.warmup} "
                f"(not classified)"
            )
            return
        self.log(
            f"{stamp} tap {result.number:4d} single zone {zone_name(result.zone)} confidence {result.confidence:.2f} "
            f"boards {result.boards} latency {result.latency_s * 1000:.0f} ms "
            f"(wait {result.wait_s * 1000:.0f}, engine {result.compute_s * 1000:.0f}, classify {result.classify_s * 1000:.0f}) "
            f"level {result.level_db:.0f} dB"
        )
        if double is not None:
            self.log(
                f"{stamp}         double (taps {double.first}+{double.second}, {double.interval_s:.2f} s apart) "
                f"zone {zone_name(double.zone)} confidence {double.confidence:.2f}"
            )


# --------------------------------------------------------------------------- sources


@dataclass
class Step:
    """One step of the main loop: the new chunks of the boards, at engine time `now`."""

    now: float
    chunks: dict[str, live.Chunk]
    new_take: str | None = None  # label of a take that starts here (replay)
    restarted: tuple[str, ...] = ()  # boards that reconnected
    lost: dict[str, str] = field(default_factory=dict)  # boards whose port failed, with the reason


class SerialSource:
    """The boards on their serial ports, read by the `BoardReader` threads of `record.py`.

    A reader fills the lists of its `Take`. This source swaps the `Take` for an empty one and turns the
    frames into a `Chunk`. A board whose reader stopped is opened again every `RECONNECT_S` seconds.
    """

    def __init__(self, ports: dict[str, str], log=print, clock=time.monotonic):
        self.record = load_script("record")
        self.ports = ports
        self.log = log
        self.clock = clock  # the clock of the host arrival times of the readers (replaced in the tests)
        self.readers: dict[str, object] = {}
        self.failed: dict[str, str] = {}
        self._next_try = {name: 0.0 for name in ports}
        self._restarted: list[str] = []
        self._stop = threading.Event()

    def open(self, name: str) -> bool:
        try:
            reader = self.record.BoardReader(name, self.ports[name])
            reader.start()
            reader.start_take()
        except Exception as error:  # noqa: BLE001 - a port that does not open must not stop the demonstration
            self.failed[name] = f"{type(error).__name__}: {error}"
            return False
        self.readers[name] = reader
        self.failed.pop(name, None)
        return True

    def open_all(self) -> None:
        for name in self.ports:
            if not self.open(name):
                self.log(f"board {name}: port {self.ports[name]} did not open ({self.failed[name]})")
        time.sleep(1.0)  # the info frames
        for name, reader in self.readers.items():
            self.log(f"board {name} on {reader.port}: {reader.info or 'no info frame yet'}")

    def _drain(self, name: str, reader) -> live.Chunk | None:
        with reader.lock:
            take, reader.take = reader.take, type(reader.take)(t0=reader.take.t0)
        take.finish()
        chunk = live.Chunk(
            audio=take.audio,
            seq=take.seq,
            audio_timestamp=take.audio_timestamp,
            host_time=take.audio_host_time,
            imu=take.imu,
            imu_frame_seq=take.imu_frame_seq,
            imu_frame_len=take.imu_frame_len,
            imu_frame_timestamp=take.imu_frame_timestamp,
            imu_frame_overrun=take.imu_frame_overrun,
            sync_seq=take.sync_seq,
            sync_block=take.sync_block,
            sync_end_ticks=take.sync_end_ticks,
            sync_frame=take.sync_frame,
            sync_sof_ticks=take.sync_sof_ticks,
            info=reader.info,
        )
        return chunk if chunk else None

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        for reader in self.readers.values():
            with contextlib.suppress(Exception):  # closing must not raise
                reader.close()

    def steps(self):
        while not self._stop.is_set():
            now = self.clock()
            chunks, restarted = {}, ()
            for name in self.ports:
                reader = self.readers.get(name)
                if reader is not None and (not reader.alive or reader.error is not None):
                    self.failed[name] = (
                        f"{type(reader.error).__name__}: {reader.error}" if reader.error else "port closed"
                    )
                    self.log(f"board {name}: lost ({self.failed[name]})")
                    with contextlib.suppress(Exception):
                        reader.close()
                    del self.readers[name]
                    reader = None
                    self._next_try[name] = now + RECONNECT_S
                if reader is None:
                    if now >= self._next_try[name]:
                        self._next_try[name] = now + RECONNECT_S
                        if self.open(name):
                            self.log(f"board {name}: back on {self.ports[name]}")
                            restarted += (name,)
                    continue
                try:
                    chunk = self._drain(name, reader)
                except Exception as error:  # noqa: BLE001 - a bad frame must not stop the other boards
                    self.log(f"board {name}: {type(error).__name__}: {error}")
                    continue
                if chunk is not None:
                    chunks[name] = chunk
            yield Step(now, chunks, restarted=restarted, lost=dict(self.failed))
            if not chunks:
                time.sleep(POLL_S)


class ReplaySource:
    """Recorded takes fed to the engine as the boards would send them.

    At real-time speed the source waits until the host arrival time of each block. The block times are
    those of the recording, shifted to the clock of the engine. With `fast`, there is no wait and the
    engine clock is the recorded clock: the engine then has no real-time delay (its processing time is
    still measured).
    """

    def __init__(self, takes: list[dict], fast: bool = False, start_s: float = 0.0, seconds: float | None = None):
        self.takes = takes
        self.fast = fast
        self.start_s, self.seconds = start_s, seconds
        self._stop = threading.Event()
        self.lost: dict[str, str] = {}
        self.first_blocks: list[dict[str, int]] = []  # of each take: the first block of each board that was streamed
        self.stop_blocks: list[dict[str, int]] = []  # ... and the block after the last one

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        pass

    def steps(self):
        clock = 0.0 if self.fast else time.monotonic()
        for files in self.takes:
            label = Path(next(iter(files.values()))).name.split("_", 1)[1].removesuffix(".npz")
            iterator, first, stop = live.take_chunks(files, self.start_s, self.seconds)
            self.first_blocks.append(first)
            self.stop_blocks.append(stop)
            offset = None
            yield Step(clock, {}, new_take=label)
            for host, board, chunk in iterator:
                if self._stop.is_set():
                    return
                if offset is None:
                    offset = clock + 1.0 - host
                target = host + offset
                chunk.host_time = chunk.host_time + offset
                if not self.fast:
                    while (delay := target - time.monotonic()) > 0:
                        if self._stop.is_set():
                            return
                        time.sleep(min(delay, 0.05))
                    now = time.monotonic()
                else:
                    now = target
                yield Step(now, {board: chunk})
            clock = (target if offset is not None else clock) + 2.0
            if not self.fast:
                clock = max(clock, time.monotonic())


# --------------------------------------------------------------------------- scoring of a replay


def labelled_rows(files: dict) -> list[dict] | None:
    """Rows of the labels file of a take (`<label>_<stamp>_labels.csv` or `<label>_labels.csv`), or None."""
    from touchwood.dataset import parse_name

    path = Path(next(iter(files.values())))
    _, label, stamp = parse_name(path)
    for name in (f"{label}_{stamp}_labels.csv", f"{label}_labels.csv"):
        if (path.parent / name).exists():
            with (path.parent / name).open(newline="") as handle:
                return list(csv.DictReader(handle))
    return None


def score_against_labels(
    results: list[tuple[Result, Double | None]],
    rows: list[dict],
    first_blocks: dict[str, int],
    stop_blocks: dict[str, int] | None = None,
    tolerance_samples: int = 480,
) -> dict:
    """Compare the results of a replayed take with its labelled taps.

    A live tap belongs to the labelled tap that has the nearest onset on the first board of the tap, if it is
    less than `tolerance_samples` (30 ms) away and no other live tap has it. With `stop_blocks`, only the
    labelled taps that the engine could find count: those that start after its warm-up of
    `live.WARMUP_S` seconds and end 0.25 s before the end of the stream.

    Returns the counts and accuracies in percent: the labelled taps, those that a live tap found (recall),
    the live taps without a labelled tap (extra), the single-tap accuracy over the classified taps that
    have a label, and the double-tap accuracy over the pairs whose two taps have the same label.
    """
    zones = np.array([S.zone_of_label(row["label"], S.POINT_GRID, ZONES) for row in rows])
    onsets = {b: np.array([float(row[f"onset_{b}"]) for row in rows]) for b in first_blocks if f"onset_{b}" in rows[0]}
    reference = next(b for b in first_blocks if b in onsets)
    eligible = np.ones(len(rows), dtype=bool)
    if stop_blocks is not None:
        low = live.BLOCK * first_blocks[reference] + live.WARMUP_S * live.FS
        high = live.BLOCK * stop_blocks[reference] - 0.25 * live.FS
        eligible = (onsets[reference] >= low) & (onsets[reference] <= high)
    row_of: dict[int, int] = {}
    taken: set[int] = set()
    for result, _ in results:
        if result.tap is None:
            continue
        board = next((b for b in result.tap.boards if b in onsets), None)
        if board is None:
            continue
        sample = result.tap.boards[board].onset + live.BLOCK * first_blocks[board]
        distance = np.abs(onsets[board] - sample)
        j = int(np.argmin(distance))
        if distance[j] <= tolerance_samples and j not in taken:
            taken.add(j)
            row_of[result.number] = j
    in_span = {number: j for number, j in row_of.items() if eligible[j]}
    n_eligible = int(eligible.sum())
    single = [(r, row_of[r.number]) for r, _ in results if r.state == "ok" and r.number in in_span]
    single_correct = sum(r.zone == zones[j] for r, j in single)
    pairs = []
    for _, double in results:
        if double is not None and double.first in in_span and double.second in in_span:
            a, b = row_of[double.first], row_of[double.second]
            if zones[a] == zones[b]:
                pairs.append(double.zone == zones[a])
    classified = [r for r, _ in results if r.state == "ok"]
    taps = [r for r, _ in results if r.tap is not None]
    latency = np.array([r.latency_s for r in classified])
    return {
        "labelled": n_eligible,
        "found": len(in_span),
        "recall": 100.0 * len(in_span) / max(n_eligible, 1),
        "extra": len(taps) - len(row_of),
        "single_taps": len(single),
        "single_accuracy": 100.0 * single_correct / len(single) if single else float("nan"),
        "double_pairs": len(pairs),
        "double_accuracy": 100.0 * float(np.mean(pairs)) if pairs else float("nan"),
        "latency_median_ms": float(np.median(latency) * 1000) if len(latency) else float("nan"),
        "latency_p95_ms": float(np.percentile(latency, 95) * 1000) if len(latency) else float("nan"),
        "latency_max_ms": float(latency.max() * 1000) if len(latency) else float("nan"),
    }


def score_guided(results: list[tuple[Result, Double | None]], label: str) -> tuple[int, int, int, int]:
    """Counts for a guided take (all its taps are on one point): (single correct, single, double correct, double)."""
    zone = S.zone_of_label(label, S.POINT_GRID, ZONES)
    singles = [r.zone == zone for r, _ in results if r.state == "ok"]
    doubles = [d.zone == zone for _, d in results if d is not None]
    return sum(singles), len(singles), sum(doubles), len(doubles)


def print_replay_score(session: Session, source: ReplaySource, log=print) -> None:
    """Score each replayed take against its labels, and print the counts.

    A continuous take needs its labels file. A guided take (label `p<column>_<row>`) is scored with its own
    label. The guided takes are in random order of the points, so their running statistics are those of a
    demonstration in which the operator taps at random places.
    """
    from touchwood.dataset import parse_name

    bounds = [*session.take_starts, len(session.results)]
    guided = np.zeros(4, dtype=int)
    for k, (files, first) in enumerate(zip(source.takes, source.first_blocks)):
        results = session.results[bounds[k] : bounds[k + 1]]
        label = parse_name(Path(next(iter(files.values()))))[1]
        if S.TAP_POINT.fullmatch(label):
            guided += score_guided(results, label)
            continue
        rows = labelled_rows(files)
        if rows is None or not first:
            continue
        score = score_against_labels(results, rows, first, source.stop_blocks[k])
        log(
            f"score against the labels: {score['found']} of {score['labelled']} labelled taps found "
            f"({score['recall']:.1f} %), {score['extra']} extra taps; "
            f"single-tap accuracy {score['single_accuracy']:.1f} % on {score['single_taps']} taps, "
            f"double-tap accuracy {score['double_accuracy']:.1f} % on {score['double_pairs']} pairs; "
            f"latency median {score['latency_median_ms']:.0f} ms, 95th percentile {score['latency_p95_ms']:.0f} ms, "
            f"maximum {score['latency_max_ms']:.0f} ms"
        )
    if guided[1]:
        log(
            f"score of the guided takes: single-tap accuracy {100 * guided[0] / guided[1]:.1f} % on {guided[1]} taps, "
            f"double-tap accuracy {100 * guided[2] / max(guided[3], 1):.1f} % on {guided[3]} pairs "
            f"(the taps of one take are on one point; a pair joins two taps less than {DOUBLE_TAP_S} s apart)"
        )


# --------------------------------------------------------------------------- display


class Display:
    """A window with the table, the 4 x 2 grid and the boards. The zone of the result is lit.

    The shade of each zone follows its class probability. The single result shows at once. The double result
    replaces it and draws the border of the zone in white.
    """

    def __init__(self, boards: tuple[str, ...], backend: str | None = None):
        import matplotlib

        if backend:
            matplotlib.use(backend)
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Rectangle

        self.plt = plt
        plt.rcParams.update({"font.family": "DejaVu Sans"})
        self.fig = plt.figure(figsize=(13, 7.4), facecolor="#101418")
        self.fig.canvas.manager.set_window_title("touchwood live demonstration") if self.fig.canvas.manager else None
        self.ax = self.fig.add_axes([0.03, 0.20, 0.94, 0.60], facecolor="#101418")
        self.ax.set_xlim(-6, TABLE_CM[0] + 6)
        self.ax.set_ylim(TABLE_CM[1] + 6, -6)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.axis("off")
        self.ax.add_patch(Rectangle((-3, -3), TABLE_CM[0] + 6, TABLE_CM[1] + 6, fc="#3a2b1d", ec="#6b5238", lw=2))
        self.cells = []
        width, height = TABLE_CM[0] / ZONES[0], TABLE_CM[1] / ZONES[1]
        for zone in range(N_ZONES):
            column, row = zone % ZONES[0], zone // ZONES[0]
            cell = Rectangle(
                (column * width, row * height), width, height, fc="#4a3826", ec="#8a6d4b", lw=1.5, alpha=1.0
            )
            self.ax.add_patch(cell)
            self.cells.append(cell)
            self.ax.text(
                column * width + 3, row * height + 3, str(zone), color="#c9b28f", fontsize=13, va="top", alpha=0.8
            )
        self.glow = [
            Rectangle((c * width, r * height), width, height, fc="#2ee6a6", ec="none", alpha=0.0)
            for r in range(ZONES[1])
            for c in range(ZONES[0])
        ]
        for patch in self.glow:
            self.ax.add_patch(patch)
        self.outline = Rectangle((0, 0), width, height, fc="none", ec="white", lw=5, visible=False)
        self.target = Rectangle((0, 0), width, height, fc="none", ec="#4fc3ff", lw=5, ls="--", visible=False)
        self.ax.add_patch(self.outline)
        self.ax.add_patch(self.target)
        self.boards = {}
        for name in boards:
            x, y = BOARD_POSITIONS[name]
            disc = Circle((x, y), 4.2, fc="#888", ec="white", lw=1.5, zorder=5)
            self.ax.add_patch(disc)
            self.ax.text(x, y, name, color="white", fontsize=13, fontweight="bold", ha="center", va="center", zorder=6)
            self.boards[name] = disc
        self.title = self.fig.text(
            0.5, 0.94, "touchwood: where did you tap?", color="white", fontsize=24, ha="center", parse_math=False
        )
        self.big = self.fig.text(
            0.5, 0.115, "", color="#2ee6a6", fontsize=30, fontweight="bold", ha="center", parse_math=False
        )
        self.small = self.fig.text(0.5, 0.062, "", color="#d8dee4", fontsize=15, ha="center", parse_math=False)
        self.notice = self.fig.text(0.5, 0.875, "", color="#4fc3ff", fontsize=17, ha="center", parse_math=False)
        self.status = self.fig.text(0.5, 0.018, "", color="#8b98a5", fontsize=12, ha="center", parse_math=False)
        self._lit_until = 0.0
        plt.ion()
        self.fig.show()

    COLOURS: ClassVar[dict[str, str]] = {
        "ok": "#4cd964",
        "warming up": "#ffcc00",
        "lost": "#ff453a",
        "no data": "#8e8e93",
        "no IMU": "#ff9f0a",
    }

    def show_prompt(self, text: str, zone: int | None = None) -> None:
        self.notice.set_text(text)
        self.target.set_visible(zone is not None)
        if zone is not None:
            width, height = TABLE_CM[0] / ZONES[0], TABLE_CM[1] / ZONES[1]
            self.target.set_xy(((zone % ZONES[0]) * width, (zone // ZONES[0]) * height))

    def show_single(self, result: Result) -> None:
        self._light(result.probabilities, outline=False)
        self.big.set_text(f"zone {result.zone}")
        self.big.set_color("#ffd60a")
        self.small.set_text(
            f"single tap: confidence {result.confidence * 100:.0f} %    latency {result.latency_s * 1000:.0f} ms"
        )

    def show_double(self, double: Double, result: Result) -> None:
        self._light(double.probabilities, outline=True)
        self.big.set_text(f"zone {double.zone}")
        self.big.set_color("#2ee6a6")
        self.small.set_text(
            f"double tap ({double.interval_s:.2f} s apart): confidence {double.confidence * 100:.0f} %    "
            f"latency {result.latency_s * 1000:.0f} ms"
        )

    def show_text(self, big: str, small: str = "", hold: float = RESULT_HOLD_S) -> None:
        """Show a message. It goes away after `hold` seconds, unless the caller shows it again."""
        self.big.set_text(big)
        self.big.set_color("#ffd60a")
        self.small.set_text(small)
        self._lit_until = time.monotonic() + hold

    def clear_result(self) -> None:
        """Remove the lit zone and the messages."""
        for patch in self.glow:
            patch.set_alpha(0.0)
        self.outline.set_visible(False)
        self.big.set_text("")
        self.small.set_text("")
        self._lit_until = 0.0

    def _light(self, probabilities: np.ndarray, outline: bool) -> None:
        for patch, p in zip(self.glow, probabilities):
            patch.set_alpha(float(0.08 + 0.85 * p))
            patch.set_facecolor("#2ee6a6" if outline else "#ffd60a")
        best = int(np.argmax(probabilities))
        width, height = TABLE_CM[0] / ZONES[0], TABLE_CM[1] / ZONES[1]
        self.outline.set_xy(((best % ZONES[0]) * width, (best // ZONES[0]) * height))
        self.outline.set_visible(outline)
        self._lit_until = time.monotonic() + RESULT_HOLD_S

    def refresh(self, status: dict[str, str], line: str) -> None:
        for name, disc in self.boards.items():
            disc.set_facecolor(self.COLOURS.get(status.get(name, "no data"), "#8e8e93"))
        self.status.set_text(line)
        if self._lit_until and time.monotonic() > self._lit_until:
            self.clear_result()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    @property
    def open(self) -> bool:
        return self.plt.fignum_exists(self.fig.number)

    def close(self) -> None:
        self.plt.close(self.fig)


# --------------------------------------------------------------------------- run


def command_thread(commands: queue.Queue) -> None:
    """Terminal commands, see `run`."""
    if not sys.stdin or not sys.stdin.isatty():
        return

    def read() -> None:
        for line in sys.stdin:
            commands.put(line.strip().lower())

    threading.Thread(target=read, daemon=True).start()


def live_boards(engine: live.LiveEngine, now: float) -> tuple[str, ...]:
    """The boards that take part in the taps: ready, and with microphone and IMU features (status `ok`)."""
    return tuple(name for name, state in engine.status(now).items() if state == "ok")


DISPLAY_FAILURES = 5  # the window is switched off after this many failures in a row
ERROR_REPEAT_S = 5.0  # an error message that repeats is logged once in this time
ERROR_SHOW_S = 10.0  # the window shows the last error for this time
ERROR_TEXT = 100  # characters of the last error in the window

CSV_COLUMNS = (
    "time",
    "tap",
    "state",
    "boards",
    "zone",
    "confidence",
    "double_zone",
    "double_confidence",
    "latency_ms",
    "level_db",
)


def run(
    source, engine: live.LiveEngine, session: Session, display: Display | None, log=print, csv_path: Path | None = None
):
    """The main loop. Returns when the source ends, the window closes or the operator types `q`.

    Terminal commands: `q` stop, `u` remove the last calibration tap, `f` finish the calibration with the taps
    that it has, `r` bring back the statistics of the calibration (without calibration: start them again),
    `s` print the counters of the detector and the state of the boards.

    Every step is protected, and the same error message is logged once in 5 s. An error in the engine empties
    its buffers (`reset_all`). An error in the handling of a tap, in the file of the taps or in the window does
    not. After 5 failures of the window in a row, the program closes the window and the log goes on. The last
    error shows in the status line of the window for `ERROR_SHOW_S` seconds.
    """
    commands: queue.Queue = queue.Queue()
    command_thread(commands)
    writer = handle = None
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not csv_path.exists() or csv_path.stat().st_size == 0
        handle = csv_path.open("a", newline="")  # a restart adds to the file of the session
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(CSV_COLUMNS)
    errors: dict[str, float] = {}
    state = {
        "display": display,
        "failures": 0,
        "warned": False,
        "notes": 0,
        "next_refresh": 0.0,
        "prompt": "",
        "error": ("", -np.inf),  # the last error and the time when it came
    }

    def fail(label: str, error: Exception, reset: bool) -> None:
        message = f"{label}: {type(error).__name__}: {error}"
        now = time.monotonic()
        state["error"] = (message, now)
        if now - errors.get(message, -np.inf) > ERROR_REPEAT_S:
            errors[message] = now
            log(message + (" (the buffers of the detector are emptied)" if reset else ""))
        if reset:
            engine.reset_all()
            session.classifier.pending = None

    def handle_tap(tap: live.Tap) -> None:
        result, double = session.on_tap(tap)
        if tap.source != "sync_frames" and not state["warned"]:
            log("warning: no shared clock from the sync frames, the time differences use the host arrival time")
            state["warned"] = True
        if writer is not None:
            row = [
                f"{tap.host_time:.3f}",
                result.number,
                result.state,
                result.boards,
                "" if result.zone is None else result.zone,
                "" if result.confidence is None else f"{result.confidence:.3f}",
                "" if double is None else double.zone,
                "" if double is None else f"{double.confidence:.3f}",
                f"{result.latency_s * 1000:.0f}",
                f"{result.level_db:.1f}",
            ]
            writer.writerow(row)
            handle.flush()
        window = state["display"]
        if window is not None:
            if result.state == "ok":
                window.show_single(result)
            if double is not None:
                window.show_double(double, result)
            if result.state == "ignored":
                window.show_text("tap not used", result.message)
            if result.state == "discarded":
                window.show_text("refitting", "this tap was discarded")

    def refresh(step: Step) -> bool:
        """Update the window or the prompt. Returns false when the window was closed."""
        window = state["display"]
        if window is None:
            prompt = session.prompt()
            if prompt and prompt != state["prompt"]:
                log(prompt)
            state["prompt"] = prompt
            return True
        if step.now < state["next_refresh"]:
            return True
        state["next_refresh"] = step.now + 0.04
        if not window.open:
            return False
        status = engine.status(step.now)
        for name in step.lost:
            status[name] = "lost"
        if session.take_fit_ended():
            window.clear_result()
        window.show_prompt(session.prompt(), session.calibration.target if session.calibrating else None)
        if session.fitting:
            window.show_text("refitting", "the taps are discarded until the fit ends")
        line = "boards " + "   ".join(f"{n}: {s}" for n, s in status.items())
        line += f"    statistics: {session.classifier.taps_in_statistics} taps    taps found: {engine.counts['taps']}"
        message, when = state["error"]
        if time.monotonic() - when < ERROR_SHOW_S:
            # One line, at most ERROR_TEXT characters: a long message would run off the window.
            text = " ".join(str(message).split())
            line += f"    last error: {text[:ERROR_TEXT]}"
        window.refresh(status, line)
        state["failures"] = 0  # only a refresh that worked ends a series of failures
        return True

    try:
        for step in source.steps():
            try:
                if step.new_take is not None:
                    engine.reset_all()
                    session.start_take()
                    log(f"take {step.new_take}")
                for name in step.restarted:
                    engine.restart_board(name)
                session.live_boards = live_boards(engine, step.now)
                taps = engine.ingest(step.chunks, step.now) if step.chunks else engine.poll(step.now)
                for note in engine.notes[state["notes"] :]:
                    log(note)
                state["notes"] = len(engine.notes)
            except Exception as error:  # noqa: BLE001 - the demonstration goes on
                fail("detector", error, True)
                state["notes"] = len(engine.notes)
                taps = []
            for tap in taps:
                try:
                    handle_tap(tap)
                except Exception as error:  # noqa: BLE001
                    fail(f"tap {tap.number}", error, False)
            try:
                session.poll()
            except Exception as error:  # noqa: BLE001
                fail("fit", error, False)
            try:
                if not refresh(step):
                    break
            except Exception as error:  # noqa: BLE001
                state["failures"] += 1
                fail("window", error, False)
                if state["failures"] >= DISPLAY_FAILURES:
                    with contextlib.suppress(Exception):
                        state["display"].close()
                    state["display"] = None
                    log("the window is switched off, the log goes on")
            while not commands.empty():
                command = commands.get()
                if command == "q":
                    return
                try:
                    if command == "u":
                        session.undo()
                    elif command == "f":
                        session.finish_calibration()
                    elif command == "r":
                        log(session.classifier.restart_statistics())
                    elif command == "s":
                        log(f"engine {engine.counts}  boards {engine.status(step.now)}")
                except Exception as error:  # noqa: BLE001
                    fail(f"command {command}", error, False)
    except KeyboardInterrupt:
        log("stopped")
    finally:
        source.close()
        if handle is not None:
            handle.close()


def parse_ports(text: str) -> dict[str, str]:
    return dict(item.split("=", 1) for item in text.split(","))


def parse_boards(text: str) -> tuple[str, ...]:
    boards = tuple(text.upper())
    unknown = sorted(set(boards) - set(BOARD_POSITIONS))
    if unknown or len(set(boards)) != len(boards) or len(boards) < 2:
        raise argparse.ArgumentTypeError("--boards needs two or more different letters from ABCD, for example ABC")
    return boards


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="fit the models on session 2 and save them")
    mode.add_argument("--replay", nargs="+", type=Path, metavar="TAKE", help="npz files of recorded takes, all boards")
    parser.add_argument("--boards", type=parse_boards, default=("A", "B", "C"), help="boards of the model, ABC or ABCD")
    parser.add_argument("--model", type=Path, help="model file (default data/live/model_<boards>.joblib)")
    parser.add_argument("--data", type=Path, default=HOST / "data" / "raw", help="recordings, for --train")
    parser.add_argument(
        "--no-selection", action="store_true", help="--train: first hyperparameters of the grid, no inner folds"
    )
    parser.add_argument("--minimum-boards", type=int, default=2, help="--train: fewest boards of a model (default 2)")
    parser.add_argument(
        "--exclude-take",
        action="append",
        default=[],
        help="--train: leave out the takes whose label matches this regular expression",
    )
    parser.add_argument("--ports", type=parse_ports, help="board=port pairs: A=/dev/serial/by-id/...,B=...")
    parser.add_argument(
        "--sequential-calibration",
        action="store_true",
        help="ask the calibration taps zone after zone (zone 0 K times, then zone 1, ...) instead of in random order",
    )
    parser.add_argument(
        "--calibration",
        type=int,
        nargs="?",
        const=8,
        default=0,
        metavar="K",
        help="tap each zone K times first (default 8)",
    )
    parser.add_argument(
        "--refit", action="store_true", help="fit the models again with the calibration taps, weight 10"
    )
    parser.add_argument(
        "--warmup-taps", type=int, default=WARMUP_TAPS, help="taps for the first statistics (default 8)"
    )
    parser.add_argument(
        "--running-statistics",
        action="store_true",
        help="every tap updates the statistics, with no end (default: fixed after a calibration, "
        f"or after {STATISTICS_TAPS} taps without calibration)",
    )
    parser.add_argument("--no-display", action="store_true", help="terminal only")
    parser.add_argument(
        "--csv", type=Path, help="add one line for each tap to this file (the header only for a new file)"
    )
    parser.add_argument("--replay-fast", action="store_true", help="--replay: no wait between the blocks")
    parser.add_argument("--replay-start", type=float, default=0.0, help="--replay: start of each take, in seconds")
    parser.add_argument("--replay-seconds", type=float, help="--replay: length of the part of each take")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.model is None:
        args.model = DEFAULT_MODEL_DIRECTORY / f"model_{''.join(args.boards)}.joblib"
    if not args.train and args.replay is None and not args.ports:
        parser.error("give --train, --replay or --ports")
    if args.calibration and args.replay is not None:
        parser.error("--calibration needs an operator: it does not work with --replay")
    if args.sequential_calibration and not args.calibration:
        parser.error("--sequential-calibration needs --calibration")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    if args.train:
        model = train_model(
            args.data,
            args.boards,
            selection=not args.no_selection,
            seed=args.seed,
            exclude_takes=tuple(args.exclude_take),
            minimum_boards=args.minimum_boards,
        )
        save_model(model, args.model)
        print(f"model saved to {args.model}")
        return 0
    model = load_model(args.model)
    boards = tuple(model["boards"])
    if args.replay is not None:
        takes = [{b: p for b, p in take.items() if b in boards} for take in live.group_takes(args.replay)]
        takes = [t for t in takes if len(t) >= 2]
        if not takes:
            raise SystemExit(f"no take with two or more of the boards {''.join(boards)} in the given files")
        source = ReplaySource(takes, args.replay_fast, args.replay_start, args.replay_seconds)
    else:
        ports = {b: p for b, p in args.ports.items() if b in boards}
        missing = sorted(set(boards) - set(ports))
        if missing:
            print(f"no port for board {''.join(missing)}: the model works with the others")
        source = SerialSource(ports)
        source.open_all()
    engine = live.LiveEngine(boards)
    classifier = Classifier(model, args.warmup_taps, running=args.running_statistics)
    calibration = (
        Calibration(args.calibration, random.Random(args.seed), sequential=args.sequential_calibration)
        if args.calibration
        else None
    )
    session = Session(classifier, calibration, args.refit)
    display = None if args.no_display else Display(boards)
    try:
        run(source, engine, session, display, csv_path=args.csv)
        if args.replay is not None:
            print_replay_score(session, source)
    finally:
        if display is not None and display.open:
            display.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
