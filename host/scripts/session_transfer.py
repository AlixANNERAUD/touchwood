"""Transfer of the tap models between sessions and between groups of passes.

    uv run --extra cpu python scripts/session_transfer.py --data data/raw --quick --workers 8 \
        --output ~/.cache/touchwood-scratch/session-transfer/quick
    .venv/bin/python scripts/session_transfer.py --data data/raw --boards ABC,ABCD --models rf,cnn \
        --output ~/session-transfer --workers 192

The experiment trains `rf`, `logreg` and the PyTorch `cnn` of the sweep on one domain and tests them on
another domain. A domain is a recording session or a group of passes of session 2. Configuration: boards A,
B and C (or the sets of `--boards`), microphone and IMU, time differences, 4 x 2 zones, knuckle taps
(`finger=knuckle` for session 1). `rf` and `logreg` use the handcrafted features. `cnn` uses the waveform
windows of each board, the log-energy of each microphone window and the time differences. The directions:

- session 2 to session 1, and session 1 to session 2;
- inside session 2: passes 1-3 to passes 4-7 (`early_to_late`), and back (`late_to_early`). Board B
  was pressed again between pass 3 and pass 4. Pass 2 used a screwdriver handle and is not a knuckle
  take. The guided takes (`p*`) start after pass 3 and join passes 4-7, unless `--exclude-guided`.

With `--session-three NAME`, train on session 2 and on sessions 1 and 2 together. Use the initial
guided takes at the eight calibration points of NAME. Score only the later taps with fixed and running statistics.

A direction needs taps in both domains. Session 1 has no board D, so a board set with D can use
directions inside session 2 and from session 2 to session 3.

The option `--time-difference-normalisation` (`none`, `per-tap` or `both`, default `none`) sets the time
columns of all models, as in the sweep (`touchwood.features.time_inputs`). `none`: the `len(boards) - 1` raw
differences in milliseconds. `per-tap`: the arrival times of each tap standardised across its boards
(`normalise_per_tap`), which gives `len(boards)` columns instead, because the zero of the first board is part of
the vector. `both`: the raw differences, then the per-tap columns. The value is a property of the inputs, so one
output folder holds one value. The script stops if `--output` holds units of a run with another value. With
`per-tap`, the transforms `time_offset` and `time_offset_level` have no raw differences to centre: the script
leaves them out of the default `--transforms` and refuses them if you select them. With `both`, they centre the
raw columns only. The other methods work on all time columns, so `standardise` also standardises the per-tap
columns of each domain. Compare the values with `standardise` to see what the per-tap normalisation adds to the
standardisation per domain.

The methods change the model inputs, then optionally calibrate with labelled taps of the target domain
(few-shot calibration, see `draw_calibration`). For `rf` and `logreg`, see `transform_matrix`. `cnn` has the
methods `none` and `standardise`. Without adaptation, `cnn` gets the inputs of the sweep (`cnn_inputs`),
with the scales of the source domain.

Standardisation per domain (`standardise`) of the `cnn` inputs, as a device can compute it:

- log-energy and time differences: mean and standard deviation of each column over the taps of the domain,
  as for the features of `rf`. A missing time difference becomes 0, the mean;
- IMU windows: for each board and axis, subtract the mean and divide by the RMS (root mean square) of the
  centred samples over all windows of the domain. This replaces the single IMU scale of the sweep. The
  device keeps a count, a sum and a sum of squares for each axis, 3 numbers for each of the 6 axes. The
  division removes the coupling gain of each board and the offsets of each sensor;
- microphone windows: no change. The sweep input divides each window by its own peak, so it does not
  depend on the gain of the domain. The gain is in the log-energy, which the standardisation covers.

The domain statistics of `standardise` (and the medians of the other methods) use every tap of the domain
without labels, also the test taps of the target domain. This is a transductive setting. It is optimistic,
because the statistics also use taps that come later than a real classification.

The causal statistics use no later tap. The source domain keeps the statistics of all its taps. The taps
of the target domain are in an order:

- `--causal-taps` N: the statistics come from the first N taps of the order. The accuracy uses only the
  later taps;
- `all`: each tap uses the statistics of all taps before it (running statistics). The accuracy uses the
  taps after the first `RUNNING_FIRST` taps.

Two orders: `recording` (take time, then position in the take) and `random` (one permutation for each
direction and draw). The recordings of a full pass visit the tap points in row-major order, so the first
taps in recording order come from one part of the table. The random order shows the effect of first taps
that spread over the table.

The units of `standardise` hold the causal results, from the same fitted source model. Each transfer unit also
records its accuracy on the later taps of each order and N (`later`), so the report compares the methods on
the same taps.

Online adaptation (`--online`), for `standardise` only: the device starts from the statistics of the first N
taps of an order and then updates running statistics with some of the later taps (`online_adaptation`). Each
tap is classified with the statistics of the taps before it. No label of the target domain is used.

- `confident`: a later tap updates the statistics only if the highest class probability of its
  classification is more than a threshold. The initial N taps always update the statistics. The threshold
  is more than 0 and less than 1;
- `confident_weighted`: the same, and the weight of the update is that probability. A tap that is not one of
  the initial N taps then counts less than an initial tap. With the threshold 0, every later tap updates the
  statistics with the weight of its probability.

The report compares both with `running` (all taps before the tap, as `all` of the causal statistics),
`initial` (only the first N taps) and the transductive result, on the taps after the first N. These taps are
the same for every method of one order and N.

Calibration: k labelled taps per zone of the target domain. `rf` and `logreg` add them to the training taps
with the weight w. `cnn` has two forms: the taps join the training taps w times (`weight`), or the head of
the source model trains on these taps only, with frozen encoders (`head`, `touchwood.torch_cnn.fine_tune_head`).

Each accuracy is also given for the taps outside a dead band: more than `BAND_CM` cm from each internal
border of the 4 x 2 grid. Double taps pair the two taps with the same session, take label, take stamp and
`tap_pair` (and tap point), and use the mean of their class probabilities.

The hyperparameters of `rf` and `logreg` come from the inner folds of the sweep (`select_parameters`) on
the source domain only, grouped by tap point. `cnn` has one width and one learning rate (`--cnn-width`,
`--cnn-learning-rate`). Its validation set, which stops the training, is a part of the source domain, as in
the sweep. The in-session reference is the cross-validation of the sweep, grouped by tap point, on the
target domain alone.

With `--cnn-second-training`, each `cnn` trains again from its best epoch, on the same taps, with a lower
learning rate (`S.CNN_FINE_TUNING_LEARNING_RATE`). This applies to the source models, to the calibration with
weights and to the in-session reference. Use a separate `--output` for each setting.

One task is one board set, direction, method, model and draw, or one reference fold. Each task writes one
JSON file under `<output>/units/`, with the class scores of every scored tap. The file `taps-<boards>.json`
gives the metadata of the rows of these scores. Run the same command again to continue after a stop. The
report (`report.md`, CSV tables and one figure per board set) is written at the end, or with `--report-only`.
"""

import os

# Set one thread per worker before NumPy and scikit-learn load.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import importlib.util
import json
import multiprocessing
import re
import sys
import time
import warnings
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from touchwood import sweep as S
from touchwood.features import (
    AUDIO_BANDS,
    AUDIO_FEATURES,
    IMU_AXES,
    IMU_FEATURES,
    TIME_DIFFERENCE_NORMALISATIONS,
)

HOST = Path(__file__).resolve().parents[1]
BOARDS = ("A", "B", "C")
ZONES = (4, 2)
MODELS = ("rf", "logreg", "cnn")
TASK_ORDER = ("cnn", "rf", "logreg")  # the longest tasks first
CNN_TRANSFORMS = ("none", "standardise")
OFFSET_TRANSFORMS = ("time_offset", "time_offset_level")  # these need raw time differences in ms
POINT_SPACING_CM = 10.0  # the tap points are the centres of the 10 cm squares (host/DATASET.md)
BORDERS_X_CM = (40.0, 80.0, 120.0)  # internal borders of the 4 x 2 grid on the 160 x 80 cm table
BORDERS_Y_CM = (40.0,)
BAND_CM = 10.0
CAUSAL_TAPS = (8, 16, 32, 64, "all")
ORDERS = ("recording", "random")  # the order of the target taps for the causal statistics
ONLINE_TAPS = (8, 16)  # initial taps of the online adaptation
ONLINE_THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
ONLINE_METHODS = {
    "transductive": "transductive",
    "initial": "first N taps only",
    "running": "running (all taps)",
    "confident": "confident",
    "confident_weighted": "confident, weighted",
}
# Options that older `setup.json` files lack.
OLDER_DEFAULTS = {"time_difference_normalisation": "none", "cnn_second_training": False}
RUNNING_FIRST = 8  # the running statistics are scored after this many taps
METRICS = ("single", "double", "band_single", "band_double")
METRIC_TITLES = {
    "single": "single tap",
    "double": "double tap",
    "band_single": "single tap outside the band",
    "band_double": "double tap outside the band",
}
COUNTS = ("n_test", "n_pairs", "band_n_test", "band_n_pairs")
SESSION_ONE = "20261201_table1_s1"
SESSION_TWO = "20261208_table1_s2"
EARLY_PASSES = (1, 2, 3)
ACCELEROMETER_AXES = (0, 1, 2)
TRANSFORMS = ("none", "without_time", "time_offset", "standardise", "level", "time_offset_level")
TRANSFORM_TITLES = {
    "none": "no adaptation",
    "without_time": "without time differences",
    "time_offset": "time differences minus their domain median",
    "standardise": "standardisation per domain",
    "level": "level normalisation per board",
    "time_offset_level": "time offset and level normalisation",
}
DIRECTIONS = {
    "session2_to_session1": ("session2", "session1"),
    "session1_to_session2": ("session1", "session2"),
    "early_to_late": ("session2_early", "session2_late"),
    "late_to_early": ("session2_late", "session2_early"),
}
ORIGINAL_DIRECTIONS = tuple(DIRECTIONS)
SESSION_THREE_DIRECTIONS = {
    "session2_to_session3": ("session2", "session3"),
    "sessions12_to_session3": ("sessions12", "session3"),
}
DIRECTIONS.update(SESSION_THREE_DIRECTIONS)
DEFAULTS = {
    "full": {"draws": 10, "shots": (1, 2, 4, 8), "weights": (1.0, 10.0), "reference_seeds": 3},
    "quick": {"draws": 2, "shots": (1, 4), "weights": (10.0,), "reference_seeds": 1},
}
PASS_LABEL = re.compile(r"sequence_pass(\d+)_.*")


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Layout:
    """Columns of the feature matrix: level columns of each board and time-difference columns.

    `time` holds all time columns. `differences` holds the columns that are raw time differences in
    milliseconds (`None`: all time columns). The per-tap columns are not raw differences.
    """

    level: tuple[int, ...]
    time: tuple[int, ...]
    width: int
    differences: tuple[int, ...] | None = None

    @property
    def raw_time(self) -> tuple[int, ...]:
        """The time columns that are raw differences in milliseconds."""
        return self.time if self.differences is None else self.differences


def time_column_counts(boards: tuple[str, ...], normalisation: str = "none") -> tuple[int, int]:
    """The number of raw difference columns and the number of time columns of a normalisation.

    `none`: `len(boards) - 1` raw columns. `per-tap`: no raw column and `len(boards)` columns, because
    the zero of the first board is part of the vector. `both`: the raw columns, then the per-tap columns.
    """
    if normalisation not in TIME_DIFFERENCE_NORMALISATIONS:
        raise ValueError(f"unknown time-difference normalisation: {normalisation}")
    raw = 0 if normalisation == "per-tap" else len(boards) - 1
    per_tap = len(boards) if normalisation in ("per-tap", "both") else 0
    return raw, raw + per_tap


def feature_layout(boards: tuple[str, ...] = BOARDS, normalisation: str = "none") -> Layout:
    """Column layout of `ConfigurationData.matrix` for both sensors and time differences.

    Each board has its microphone block (`AUDIO_FEATURES` columns), then its IMU block
    (`IMU_FEATURES` columns). The time columns follow the last board (`time_column_counts`). The level
    columns are the log10 peak and log10 RMS of the microphone, and the log10 RMS and log10 peak of each
    accelerometer axis.
    """
    per_axis = IMU_FEATURES // IMU_AXES
    level, offset = [], 0
    for _ in boards:
        level += [offset + AUDIO_BANDS, offset + AUDIO_BANDS + 1]
        offset += AUDIO_FEATURES
        level += [offset + axis * per_axis + j for axis in ACCELEROMETER_AXES for j in (0, 1)]
        offset += IMU_FEATURES
    raw, count = time_column_counts(boards, normalisation)
    return Layout(
        tuple(level), tuple(range(offset, offset + count)), offset + count, tuple(range(offset, offset + raw))
    )


@dataclass
class Experiment:
    """The eligible taps of one board set, with the domains as row indices.

    `sequence` is the rank of each tap in recording order. `outside` marks the taps outside the dead band.
    `windows` and `time` are the inputs of `cnn` (`None` without `cnn`). `taps` holds the metadata of
    each row that the unit files refer to.
    """

    matrix: np.ndarray
    y: np.ndarray
    point: np.ndarray
    pairs: np.ndarray
    domains: dict[str, np.ndarray]
    layout: Layout
    sequence: np.ndarray
    outside: np.ndarray
    notes: list[str] = field(default_factory=list)
    boards: tuple[str, ...] = BOARDS
    windows: dict[str, np.ndarray] | None = None
    time: np.ndarray | None = None
    taps: dict[str, list] = field(default_factory=dict)

    def ordered(self, rows: np.ndarray) -> np.ndarray:
        """The rows in recording order."""
        return rows[np.argsort(self.sequence[rows], kind="stable")]


def recording_ranks(sessions: np.ndarray, take_stamps: np.ndarray) -> np.ndarray:
    """Rank of each row in recording order: session name, take stamp, then position in the take.

    The session names start with the date and the take stamps are `HHMMSS`, so the text order is the time
    order. The loader keeps the taps of one take in the order of their onsets.
    """
    order = np.lexsort((np.arange(len(sessions)), np.asarray(take_stamps, str), np.asarray(sessions, str)))
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(len(order))
    return ranks


def outside_band(labels, band: float = BAND_CM) -> np.ndarray:
    """True for the tap points more than `band` cm from each internal zone border.

    The point `p<column>_<row>` is at x = 5 + 10 column cm and y = 5 + 10 row cm.
    """
    result = []
    for label in labels:
        column, row = (int(part) for part in str(label)[1:].split("_"))
        x, y = (POINT_SPACING_CM * (index + 0.5) for index in (column, row))
        distance = min(*(abs(x - border) for border in BORDERS_X_CM), *(abs(y - border) for border in BORDERS_Y_CM))
        result.append(distance > band)
    return np.array(result, dtype=bool)


def pass_groups(
    sessions: np.ndarray,
    take_labels: np.ndarray,
    take_stamps: np.ndarray,
    session: str,
    early_passes: tuple[int, ...] = EARLY_PASSES,
    include_guided: bool = True,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Masks of the early and late passes of `session`, and a note on the guided takes.

    A take `sequence_pass<n>_*` is early if `n` is in `early_passes` and late if `n` is larger.
    A guided take (label `p<column>_<row>`) is late if it starts after the start of the last early
    pass; the recording is sequential, so it then also ends after that pass. Other guided takes are left out.
    """
    in_session = sessions == session
    numbers = np.array([int(m.group(1)) if (m := PASS_LABEL.fullmatch(str(t))) else -1 for t in take_labels])
    guided = in_session & np.array([bool(S.TAP_POINT.fullmatch(str(t))) for t in take_labels])
    early = in_session & np.isin(numbers, early_passes)
    late = in_session & (numbers > max(early_passes))
    stamps = np.array([int(s) if str(s).isdigit() else -1 for s in take_stamps])
    if not guided.any():
        return early, late, "no guided takes"
    if not include_guided:
        return early, late, f"{int(guided.sum())} guided taps left out (--exclude-guided)"
    last_early = stamps[early].max(initial=-1)
    after = guided & (stamps > last_early)
    late = late | after
    note = f"{int(after.sum())} guided taps join the late passes (they start after the last early pass)"
    if (guided & ~after).any():
        note += f", {int((guided & ~after).sum())} guided taps left out (they start before)"
    return early, late, note


def build_experiment(
    dataset: S.Dataset,
    include_guided: bool = True,
    boards: tuple[str, ...] = BOARDS,
    with_windows: bool = False,
    normalisation: str = "none",
) -> Experiment:
    """The taps with windows of every board of `boards`. A domain can be empty (no taps of a board).

    `normalisation` is the normalisation of the time differences (`features.time_inputs`). It sets the
    time columns of the feature matrix and the time inputs of `cnn`.
    """
    configuration = S.Configuration(boards, "both", True, ZONES, "rf", time_difference_normalisation=normalisation)
    data = dataset.for_configuration(configuration)
    rows = data.rows
    layout = feature_layout(boards, normalisation)
    if data.matrix.shape[1] != layout.width:
        raise ValueError(f"unexpected feature matrix width {data.matrix.shape[1]}, expected {layout.width}")
    index = np.full(dataset.taps, -1)
    index[rows] = np.arange(len(rows))
    pairs = index[dataset.pairs]
    pairs = pairs[(pairs >= 0).all(axis=1)]
    sessions = dataset.sessions[rows]
    stamps = dataset.raw["take_stamp"][rows]
    early, late, note = pass_groups(
        sessions, dataset.raw["take_label"][rows], stamps, SESSION_TWO, EARLY_PASSES, include_guided
    )
    domains = {
        "session1": np.flatnonzero(sessions == SESSION_ONE),
        "session2": np.flatnonzero(sessions == SESSION_TWO),
        "session2_early": np.flatnonzero(early),
        "session2_late": np.flatnonzero(late),
    }
    labels = np.asarray(dataset.labels)[dataset.point[rows]]
    outside = outside_band(labels)
    windows = None
    if with_windows:
        windows = S.crop_windows(dataset.raw, configuration, rows)
    taps = {
        "point": labels.tolist(),
        "zone": data.y[rows].tolist(),
        "session": sessions.tolist(),
        "take_label": dataset.raw["take_label"][rows].tolist(),
        "take_stamp": stamps.tolist(),
        "tap_pair": dataset.raw["tap_pair"][rows].tolist(),
        "outside_band": outside.tolist(),
    }
    return Experiment(
        data.matrix[rows],
        data.y[rows],
        dataset.point[rows],
        pairs,
        domains,
        layout,
        recording_ranks(sessions, stamps),
        outside,
        [note],
        boards,
        windows,
        data.time[rows],
        taps,
    )


def add_session_three(experiment: Experiment, target: str, last_stamp: str | None = None) -> None:
    """Reserve the initial calibration takes, including repeats after an interrupted run."""
    domains, taps = experiment.domains, experiment.taps
    rows = experiment.ordered(np.flatnonzero(np.asarray(taps["session"]) == target))
    labels = np.asarray(taps["take_label"])[rows]
    stamps = np.asarray(taps["take_stamp"])[rows]
    # The loader already removed the coupling check and the noise takes.
    points = {f"p{column:02}_{row:02}" for column in range(1, 16, 4) for row in (1, 5)}
    if target[:8] <= SESSION_TWO[:8]:
        raise ValueError(f"{target}: session 3 must follow session 2")
    if last_stamp is not None:
        if not re.fullmatch(r"(?:[01][0-9]|2[0-3])[0-5][0-9][0-5][0-9]", last_stamp):
            raise ValueError("--last-calibration-stamp must be a time in HHMMSS format")
        # A board can lose all the taps of the last calibration take.
        count = int((stamps <= last_stamp).sum())
        for stamp, label in zip(stamps[:count], labels[:count]):
            if label not in points:
                raise ValueError(f"{target}: {label} at {stamp} is not a calibration point")
    else:
        count, early = 0, ""
        for (stamp, label), take in groupby(zip(stamps, labels)):
            size = len(list(take))
            if label not in points:
                # The normal end of the calibration: the first test take.
                break
            # A take at a calibration point can also be the first natural double tap (2 taps, one pair).
            # A calibration take has 8 taps and never forms a pair.
            if np.isin(experiment.pairs, rows[count : count + size]).all(axis=1).any():
                reason = "the take contains a complete pair"
            elif size <= 2:
                reason = f"the take has only {size} loaded taps"
            else:
                count += size
                continue
            early = f" Calibration ended before {stamp} at {label} because {reason}."
            print(f"Warning for boards {''.join(experiment.boards)}:{early}", file=sys.stderr)
            break
    missing = points - set(labels[:count])
    if missing:
        hint = f"{early} Give --last-calibration-stamp to include it." if last_stamp is None and early else ""
        raise ValueError(f"{target}: missing guided calibration points {', '.join(sorted(missing))}.{hint}")
    if count == len(rows):
        raise ValueError(f"{target}: no test taps after calibration")
    guided = np.array([bool(S.TAP_POINT.fullmatch(label)) for label in labels[count:]])
    guided_rows = rows[count:][guided]
    pairs = np.isin(experiment.pairs, guided_rows).all(axis=1).sum()
    revisits = np.isin(experiment.point[rows[count:]], experiment.point[rows[:count]]).sum()
    experiment.notes = [
        f"Guided point taps in session 3: {len(guided_rows)}. Complete pairs: {pairs}.",
        f"Later taps at calibration points: {revisits}.",
    ]
    domains["calibration"] = rows[:count]
    domains["session3"] = rows[count:]
    domains["sessions12"] = (
        np.concatenate([domains["session1"], domains["session2"]])
        if len(domains["session1"]) and len(domains["session2"])
        else np.array([], dtype=int)
    )


def available_directions(experiment: Experiment, directions) -> list[str]:
    """The directions with taps in the source and in the target domain."""
    return [d for d in directions if all(len(experiment.domains[name]) for name in DIRECTIONS[d])]


# --------------------------------------------------------------------------- methods


def centre_per_domain(matrix: np.ndarray, columns, domains: list[np.ndarray], statistic=np.nanmedian) -> np.ndarray:
    """Subtract, in each domain, the statistic of each column over the rows of that domain.

    The statistic uses only the rows of its own domain and no label. Other rows do not change.
    """
    out = np.array(matrix, dtype=float, copy=True)
    columns = np.asarray(columns, dtype=int)
    if not len(columns):
        return out
    for rows in domains:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a column without a finite value stays NaN
            centre = statistic(out[np.ix_(rows, columns)], axis=0)
        out[np.ix_(rows, columns)] -= np.nan_to_num(centre)
    return out


def standardise_per_domain(matrix: np.ndarray, domains: list[np.ndarray]) -> np.ndarray:
    """Standardise each column in each domain with the mean and standard deviation of that domain.

    A constant column gets the scale 1. Other rows do not change. NaN values stay NaN.
    """
    out = np.array(matrix, dtype=float, copy=True)
    for rows in domains:
        block = out[rows]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nan_to_num(np.nanmean(block, axis=0))
            scale = np.nan_to_num(np.nanstd(block, axis=0))
        scale[scale <= 1e-12] = 1.0
        out[rows] = (block - mean) / scale
    return out


def transform_matrix(matrix: np.ndarray, transform: str, layout: Layout, domains: list[np.ndarray]) -> np.ndarray:
    """The feature matrix of a method. `domains` are the row indices of the source and of the target.

    - `none`: unchanged;
    - `without_time`: the time-difference columns removed;
    - `time_offset`: each raw time difference minus its median in its domain (a constant clock offset per
      board). It changes only the raw difference columns (`Layout.raw_time`). A per-tap column is a
      standardised value without unit, so an offset in milliseconds has no meaning for it, and the
      transform leaves it unchanged. A layout without a raw difference column (normalisation `per-tap`)
      raises a `ValueError`;
    - `standardise`: every column standardised with the statistics of its domain;
    - `level`: each level column minus its median in its domain (a coupling gain per board and sensor);
    - `time_offset_level`: `time_offset`, then `level`.
    """
    if transform in ("time_offset", "time_offset_level") and not layout.raw_time:
        raise ValueError(f"the transform {transform!r} needs raw time differences, but the layout has none")
    if transform == "none":
        return matrix
    if transform == "without_time":
        return np.delete(matrix, layout.time, axis=1)
    if transform == "time_offset":
        return centre_per_domain(matrix, layout.raw_time, domains)
    if transform == "standardise":
        return standardise_per_domain(matrix, domains)
    if transform == "level":
        return centre_per_domain(matrix, layout.level, domains)
    if transform == "time_offset_level":
        return centre_per_domain(centre_per_domain(matrix, layout.raw_time, domains), layout.level, domains)
    raise ValueError(f"unknown transform {transform!r}")


def history_counts(taps: int, causal: int | str | None) -> np.ndarray:
    """For each tap in recording order, the number of first taps that give its statistics.

    `None`: all taps (transductive). An integer N: the first N taps. `all`: the taps before the tap.
    """
    if causal is None:
        return np.full(taps, taps)
    if causal == "all":
        return np.arange(taps)
    return np.full(taps, min(int(causal), taps))


def history_statistics(values: np.ndarray, history: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each channel over the first `history[i]` taps, for each tap i.

    `values` has the shape (taps in recording order, samples, channels). NaN values do not count. Without a
    value, the mean is 0 and the scale 1. A constant channel gets the scale 1.
    """
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)

    def cumulative(per_tap: np.ndarray) -> np.ndarray:
        return np.concatenate([np.zeros((1, per_tap.shape[1])), np.cumsum(per_tap, axis=0)])[history]

    count = cumulative(finite.sum(axis=1, dtype=float))
    divisor = np.maximum(count, 1.0)
    mean = cumulative(filled.sum(axis=1)) / divisor
    variance = np.maximum(cumulative((filled**2).sum(axis=1)) / divisor - mean**2, 0.0)
    constant = (count == 0) | (variance <= 1e-12 * np.maximum(mean**2, 1.0))
    return mean, np.where(constant, 1.0, np.sqrt(variance))


def domain_histories(source, target, causal):
    """Standardise each source session separately before pooling its rows."""
    for rows in source if isinstance(source, tuple) else (source,):
        yield rows, None
    yield target, causal


def causal_matrix(
    matrix: np.ndarray, source: np.ndarray | tuple[np.ndarray, ...], target: np.ndarray, causal: int | str
) -> np.ndarray:
    """Standardisation per domain: all taps for the source, causal statistics for the target.

    `source` and `target` are the rows of each domain in recording order. Other rows do not change.
    """
    out = np.array(matrix, dtype=float, copy=True)
    for rows, history in domain_histories(source, target, causal):
        block = out[rows]
        mean, scale = history_statistics(block[:, None, :], history_counts(len(rows), history))
        out[rows] = (block - mean) / scale
    return out


def source_imu_scale(windows: dict[str, np.ndarray], boards: tuple[str, ...], rows: np.ndarray) -> float:
    """The single IMU scale of the sweep (`S.cnn_imu_scale`), from the training rows."""
    return float(np.std(np.concatenate([np.asarray(windows[f"imu_{b}"])[rows] for b in boards]))) or 1.0


def cnn_inputs(
    experiment: Experiment,
    transform: str,
    source: np.ndarray | tuple[np.ndarray, ...],
    target: np.ndarray | None = None,
    causal: int | str | None = None,
) -> dict[str, np.ndarray]:
    """The `cnn` inputs of every row of the experiment.

    `none` gives the inputs of the sweep, with the scales of the `source` rows. `standardise` normalises each
    domain with its own statistics (see the module documentation), and `causal` applies to the target. For
    `standardise`, `source` and `target` are the rows of each domain in recording order.
    """
    configuration = S.Configuration(experiment.boards, "both", True, ZONES, "cnn")
    if transform == "none":
        scale = source_imu_scale(experiment.windows, experiment.boards, source)
        inputs = S.cnn_model_inputs(experiment.windows, configuration, scale)
        inputs["time"] = S.scaled_time(SimpleNamespace(time=experiment.time), source)[0]
        return inputs
    if transform != "standardise":
        raise ValueError(f"cnn has no transform {transform!r}")
    inputs = S.cnn_model_inputs(experiment.windows, configuration, 1.0)
    time = np.zeros(experiment.time.shape, dtype=np.float32)
    inputs["time"] = time
    for rows, history in domain_histories(source, target, causal):
        counts = history_counts(len(rows), history)
        for board in experiment.boards:
            imu = inputs[f"imu_{board}"]  # (taps, 1, samples, axes)
            block = imu[rows, 0]
            mean, scale = history_statistics(block, counts)
            imu[rows, 0] = (block - mean[:, None, :]) / scale[:, None, :]
            loge = inputs[f"loge_{board}"]  # (taps, 1)
            mean, scale = history_statistics(loge[rows, None, :], counts)
            loge[rows] = (loge[rows] - mean) / scale
        values = experiment.time[rows]
        mean, scale = history_statistics(values[:, None, :], counts)
        time[rows] = np.nan_to_num((values - mean) / scale)
    return inputs


def model_inputs(
    experiment: Experiment,
    model: str,
    transform: str,
    source: np.ndarray,
    target: np.ndarray,
    causal: int | str | None = None,
    target_order: np.ndarray | None = None,
):
    """The inputs of one method: a feature matrix for `rf` and `logreg`, a dictionary of arrays for `cnn`.

    `causal` applies only to `standardise`, to the statistics of the target domain. `target_order` gives the
    target rows in the order of these statistics (default: recording order).
    """
    ordered = experiment.ordered(source), experiment.ordered(target) if target_order is None else target_order
    if model == "cnn":
        return cnn_inputs(experiment, transform, *ordered, causal)
    if causal is not None:
        return causal_matrix(experiment.matrix, *ordered, causal)
    return transform_matrix(experiment.matrix, transform, experiment.layout, [source, target])


# --------------------------------------------------------------------------- online adaptation


def tap_statistics(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count, mean and M2 (sum of the squared deviations from the mean) of each channel of each tap.

    `values` has the shape (taps, samples, channels). NaN values do not count. Each result has the shape
    (taps, channels). A device computes these three numbers from the windows of one tap.
    """
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)
    count = finite.sum(axis=1, dtype=float)
    mean = filled.sum(axis=1) / np.maximum(count, 1.0)
    m2 = (np.where(finite, filled - mean[:, None, :], 0.0) ** 2).sum(axis=1)
    return count, mean, m2


@dataclass
class RunningStatistics:
    """Running count, mean and M2 of each channel, for several independent states (states, channels).

    A device keeps these three numbers for each channel. The update is the Welford update for a group of
    samples (Chan, Golub and LeVeque). It does not store earlier taps.
    """

    count: np.ndarray
    mean: np.ndarray
    m2: np.ndarray

    @classmethod
    def empty(cls, states: int, channels: int) -> "RunningStatistics":
        return cls(*(np.zeros((states, channels)) for _ in range(3)))

    def update(self, count: np.ndarray, mean: np.ndarray, m2: np.ndarray, weight: np.ndarray) -> None:
        """Add one tap to each state with a weight (states,). The weight 0 does not change a state."""
        added = weight[:, None] * count
        total = self.count + added
        share = np.divide(added, total, out=np.zeros_like(total), where=total > 0)
        delta = mean - self.mean
        self.m2 = self.m2 + weight[:, None] * m2 + delta**2 * self.count * share
        self.mean = self.mean + delta * share
        self.count = total

    def mean_scale(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation, with the rules of `history_statistics` for empty and constant channels."""
        variance = self.m2 / np.maximum(self.count, 1.0)
        constant = (self.count == 0) | (variance <= 1e-12 * np.maximum(self.mean**2, 1.0))
        return self.mean, np.where(constant, 1.0, np.sqrt(variance))


@dataclass
class OnlineTaps:
    """The target taps of one model: their statistics, and the model inputs for given statistics.

    `inputs(taps, mean, scale)` gives the model inputs of a batch. Row b is the tap `taps[b]`, standardised
    with `mean[b]` and `scale[b]`. The statistics have one value for each channel.
    """

    count: np.ndarray
    mean: np.ndarray
    m2: np.ndarray
    inputs: Callable


def feature_taps(matrix: np.ndarray) -> OnlineTaps:
    """The taps of a feature matrix: one channel for each column and one sample for each tap."""
    matrix = np.asarray(matrix, dtype=float)

    def inputs(taps, mean, scale):
        return (matrix[taps] - mean) / scale

    return OnlineTaps(*tap_statistics(matrix[:, None, :]), inputs)


def cnn_taps(experiment: Experiment, rows: np.ndarray) -> OnlineTaps:
    """The `cnn` inputs of the rows with the channels of `standardise`.

    Channels: the IMU axes and the log-energy of each board, then the time differences. The microphone
    windows do not change (see the module documentation).
    """
    configuration = S.Configuration(experiment.boards, "both", True, ZONES, "cnn")
    raw = S.cnn_model_inputs(experiment.windows, configuration, 1.0)
    raw = {name: values[rows] for name, values in raw.items()}
    time = experiment.time[rows]
    parts = []
    for board in experiment.boards:
        parts.append((f"imu_{board}", raw[f"imu_{board}"][:, 0]))  # (taps, samples, axes)
        parts.append((f"loge_{board}", raw[f"loge_{board}"][:, None, :]))
    parts.append(("time", time[:, None, :]))
    statistics = [tap_statistics(values) for _, values in parts]
    ends = np.cumsum([values.shape[-1] for _, values in parts])
    columns = {name: slice(end - values.shape[-1], end) for (name, values), end in zip(parts, ends)}

    def inputs(taps, mean, scale):
        batch = {name: values[taps].copy() for name, values in raw.items()}
        for board in experiment.boards:
            part = columns[f"imu_{board}"]
            batch[f"imu_{board}"][:, 0] = (raw[f"imu_{board}"][taps, 0] - mean[:, None, part]) / scale[:, None, part]
            part = columns[f"loge_{board}"]
            batch[f"loge_{board}"][:] = (raw[f"loge_{board}"][taps] - mean[:, part]) / scale[:, part]
        part = columns["time"]
        batch["time"] = np.nan_to_num((time[taps] - mean[:, part]) / scale[:, part]).astype(np.float32)
        return batch

    return OnlineTaps(*(np.concatenate(values, axis=1) for values in zip(*statistics)), inputs)


def online_adaptation(
    fitted,
    taps: OnlineTaps,
    sequences: np.ndarray,
    initial: np.ndarray,
    threshold: np.ndarray,
    weighted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify the taps in order, and update the statistics with the confident ones. No label is used.

    The states run together. `sequences` (states, positions) gives the taps of each state in their order.
    State s always adds its first `initial[s]` taps and does not classify them. It classifies each later
    tap with the statistics of the taps that it added before. It then adds that tap only if the highest class
    probability is more than `threshold[s]`, with the weight 1, or with that probability if `weighted[s]`.

    Returns the class probabilities (states, positions, classes), NaN for the initial taps, the weight of
    each update (states, positions), and the classes.
    """
    states, positions = sequences.shape
    statistics = RunningStatistics.empty(states, taps.count.shape[1])
    weights = np.ones((states, positions))
    scores, classes = None, None
    for position in range(positions):
        tap = sequences[:, position]
        active = np.flatnonzero(position >= initial)
        if len(active):
            mean, scale = statistics.mean_scale()
            batch = taps.inputs(tap[active], mean[active], scale[active])
            probabilities, classes = predict(fitted, batch, np.arange(len(active)))
            if scores is None:
                scores = np.full((states, positions, probabilities.shape[1]), np.nan)
            scores[active, position] = probabilities
            confidence = probabilities.max(axis=1)
            weight = np.where(weighted[active], confidence, 1.0)
            weights[active, position] = np.where(confidence > threshold[active], weight, 0.0)
        statistics.update(taps.count[tap], taps.mean[tap], taps.m2[tap], weights[:, position])
    return scores, weights, classes


def online_entries(
    experiment: Experiment,
    task: dict,
    settings: "Settings",
    fitted,
    transductive: tuple[np.ndarray, np.ndarray],
) -> list[dict]:
    """The results of one transfer task of `standardise` for each order, N and online method.

    `transductive` holds the probabilities of all target rows and their classes.
    """
    source_name, target_name = DIRECTIONS[task["direction"]]
    source, target = experiment.domains[source_name], experiment.domains[target_name]
    model = task["model"]
    orders = target_orders(experiment, task)
    taps = cnn_taps(experiment, target) if model == "cnn" else feature_taps(experiment.matrix[target])
    position = np.full(len(experiment.y), -1)
    position[target] = np.arange(len(target))
    states = [
        (order, first, method, threshold)
        for order in ORDERS
        for first in settings.online_taps
        if first < len(target)
        for method, threshold in (
            *(("confident", t) for t in settings.online_thresholds),
            # With the threshold 0, every tap updates, with a weight equal to its confidence.
            *(("confident_weighted", t) for t in (0.0, *settings.online_thresholds)),
        )
    ]
    if not states:
        return []
    online_scores, weights, online_classes = online_adaptation(
        fitted,
        taps,
        np.stack([position[orders[order]] for order, *_ in states]),
        np.array([first for _, first, _, _ in states]),
        np.array([threshold for *_, threshold in states]),
        np.array([method == "confident_weighted" for _, _, method, _ in states]),
    )

    entries = []

    def add(order, first, method, threshold, rows, scores, classes, update_fraction, update_weight):
        entry = {"order": order, "taps": str(first), "method": method, "threshold": threshold}
        entry["update_fraction"] = update_fraction
        entry["update_weight"] = update_weight
        entry.update(scores_accuracy(scores, classes, rows, experiment.y, experiment.pairs, outside=experiment.outside))
        entries.append({**entry, **stored_scores(rows, scores, classes)})

    for order in ORDERS:
        for first in (n for n in settings.online_taps if n < len(target)):
            rows = later_rows(orders[order], first)
            all_scores, classes = transductive
            add(order, first, "transductive", None, rows, all_scores[position[rows]], classes, None, None)
            for method, causal, fraction in (("initial", first, 0.0), ("running", "all", 1.0)):
                inputs = model_inputs(experiment, model, "standardise", source, target, causal, orders[order])
                add(order, first, method, None, rows, *predict(fitted, inputs, rows), fraction, fraction)
    for state, (order, first, method, threshold) in enumerate(states):
        sequence = orders[order]
        later = np.argsort(sequence[first:], kind="stable")  # the row order of `later_rows`
        add(
            order,
            first,
            method,
            threshold,
            sequence[first:][later],
            online_scores[state, first:][later],
            online_classes,
            float((weights[state, first:] > 0).mean()),
            float(weights[state, first:].mean()),
        )
    return entries


def draw_calibration(
    target: np.ndarray, y: np.ndarray, point: np.ndarray, shots: int, generator: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Calibration rows and test rows of the target domain for `shots` labelled taps per zone.

    In each zone, the draw takes one tap from each of `shots` random tap points of the zone, so the
    calibration taps spread over the zone. A zone with fewer points gives more taps of the same points,
    in turn, and a zone with fewer taps than `shots` gives all its taps.
    The test rows are the target rows of every other point: no tap of a calibration point is a test tap.
    """
    target = np.asarray(target)
    calibration = []
    for zone in np.unique(y[target]):
        in_zone = target[y[target] == zone]
        points = generator.permutation(np.unique(point[in_zone]))[:shots]
        taps = [list(generator.permutation(in_zone[point[in_zone] == p])) for p in points]
        taken = 0
        while taken < shots and any(taps):
            for remaining in taps:
                if remaining and taken < shots:
                    calibration.append(remaining.pop())
                    taken += 1
    calibration = np.sort(np.asarray(calibration, dtype=int))
    test = target[~np.isin(point[target], point[calibration])]
    return calibration, test


# --------------------------------------------------------------------------- fits and scores


def feature_view(matrix: np.ndarray, y: np.ndarray, point: np.ndarray, model: str) -> SimpleNamespace:
    """The attributes of `ConfigurationData` that `S.select_parameters` and `S.sklearn_fit_predict` read."""
    return SimpleNamespace(matrix=matrix, y=y, groups=point, time=None, configuration=SimpleNamespace(model=model))


@dataclass(frozen=True)
class Settings:
    """The options that every task shares."""

    plan: S.Plan
    shots: tuple[int, ...]
    weights: tuple[float, ...]
    causal_taps: tuple = CAUSAL_TAPS
    cnn_width: float = 1.0
    cnn_learning_rate: float = 0.01
    online_taps: tuple[int, ...] = ()  # empty: no online adaptation
    online_thresholds: tuple[float, ...] = ONLINE_THRESHOLDS
    cnn_second_training: bool = False


def fit_sklearn(
    matrix: np.ndarray,
    y: np.ndarray,
    model: str,
    parameters: dict,
    train: np.ndarray,
    seed: int,
    weights: np.ndarray | None = None,
):
    """The fitted pipeline of the sweep."""
    estimator = S.sklearn_pipeline(model, parameters, seed)
    fit_options = {} if weights is None else {f"{estimator.steps[-1][0]}__sample_weight": weights}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence notices of the linear model
        estimator.fit(matrix[train], y[train], **fit_options)
    return estimator


def fit_cnn(
    experiment: Experiment,
    settings: Settings,
    inputs: dict[str, np.ndarray],
    train: np.ndarray,
    seed: int,
    calibration: np.ndarray | None = None,
    weight: float = 1.0,
):
    """Fit the `cnn` of the sweep on `train`, with a part of `train` as validation set.

    Each calibration row joins the training rows `weight` times. The calibration rows are never in the
    validation set. With `cnn_second_training`, the fit continues on the same rows from the best epoch, with
    a new optimiser and a lower learning rate (`S.CNN_FINE_TUNING_LEARNING_RATE`).
    """
    from touchwood import torch_cnn

    data = SimpleNamespace(y=experiment.y, groups=experiment.point)
    fit_rows, validation_rows = S.cnn_validation_split(data, train, seed)
    if calibration is not None:
        if weight != int(weight):
            raise ValueError(f"cnn repeats the calibration taps: the weight {weight:g} is not an integer")
        fit_rows = np.concatenate([fit_rows, np.repeat(calibration, int(weight))])

    def train_once(learning_rate: float, epochs: int, initial=None):
        return torch_cnn.fit_cnn(
            inputs,
            fit_rows,
            validation_rows,
            experiment.y[fit_rows],
            experiment.y[validation_rows],
            np.arange(ZONES[0] * ZONES[1]),
            boards=experiment.boards,
            sensors="both",
            seed=seed,
            width=settings.cnn_width,
            learning_rate=learning_rate,
            n_zones=ZONES[0] * ZONES[1],
            epochs=epochs,
            initial=initial,
        )

    epochs = settings.plan.cnn_epochs
    result = train_once(settings.cnn_learning_rate, epochs)
    if settings.cnn_second_training:
        result = train_once(
            S.CNN_FINE_TUNING_LEARNING_RATE, min(epochs, S.CNN_FINE_TUNING_EPOCHS), initial=result.model
        )
    return result


def predict(fitted, inputs, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities of the rows, and the classes, of a fitted pipeline or a CNN fit."""
    if hasattr(fitted, "predict_proba"):
        return fitted.predict_proba(inputs[rows]), fitted.classes_
    return fitted.predict(inputs, rows), np.arange(ZONES[0] * ZONES[1])


def scores_accuracy(
    scores: np.ndarray,
    classes: np.ndarray,
    rows: np.ndarray,
    y: np.ndarray,
    pairs: np.ndarray,
    subset=None,
    outside: np.ndarray | None = None,
) -> dict:
    """Single-tap and double-tap accuracy of the scores of `rows`, optionally on a subset of these rows.

    A pair counts if both of its taps are in the scored rows. Its prediction is the class with the
    highest mean probability of its two taps. With `outside` (one flag for each tap of `y`), the result
    also gives the same values on the flagged taps, with the prefix `band_`.
    """
    rows = np.asarray(rows)
    if subset is not None:
        keep = np.isin(rows, subset)
        scores, rows = scores[keep], rows[keep]

    def accuracy(scores: np.ndarray, rows: np.ndarray) -> dict:
        position = np.full(len(y), -1)
        position[rows] = np.arange(len(rows))
        local = position[pairs]
        local = local[(local >= 0).all(axis=1)]
        single = float((classes[scores.argmax(axis=1)] == y[rows]).mean()) if len(rows) else None
        double = None
        if len(local):
            double = float((classes[scores[local].mean(axis=1).argmax(axis=1)] == y[rows[local[:, 0]]]).mean())
        return {"single": single, "double": double, "n_test": len(rows), "n_pairs": len(local)}

    result = accuracy(scores, rows)
    if outside is not None:
        keep = outside[rows]
        result.update({f"band_{key}": value for key, value in accuracy(scores[keep], rows[keep]).items()})
    return result


def calibration_generator(direction: str, draw: int, shots: int) -> np.random.Generator:
    """The same calibration taps for every method and model of one direction, draw and shot count."""
    return np.random.default_rng(np.random.SeedSequence([list(DIRECTIONS).index(direction), draw, shots]))


def stored_scores(rows: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> dict:
    """The scored rows (see `taps-<boards>.json`) and their probabilities in zone order, 4 decimals."""
    ordered = np.zeros((len(rows), ZONES[0] * ZONES[1]))
    ordered[:, np.asarray(classes, dtype=int)] = scores
    return {"rows": np.asarray(rows).tolist(), "scores": np.round(ordered, 4).tolist()}


def target_orders(experiment: Experiment, task: dict) -> dict[str, np.ndarray]:
    """The target rows in recording order and in a random order. The random order depends only on the
    direction and the draw, so every method and model gets the same one."""
    target = experiment.domains[DIRECTIONS[task["direction"]][1]]
    seed = np.random.SeedSequence([list(DIRECTIONS).index(task["direction"]), task["draw"], 0])
    return {"recording": experiment.ordered(target), "random": np.random.default_rng(seed).permutation(target)}


def later_rows(order: np.ndarray, causal: int | str) -> np.ndarray:
    """The rows that come after the taps of the first statistics (see `history_counts`)."""
    first = RUNNING_FIRST if causal == "all" else int(causal)
    return np.sort(order[first:])


def session_three_task(experiment: Experiment, task: dict, settings: Settings) -> dict:
    """Fit once with the labelled prefix. Compare fixed and running statistics on the same later taps."""
    domains = experiment.domains
    source_name, _ = DIRECTIONS[task["direction"]]
    source = domains[source_name]
    calibration, test = domains["calibration"], domains["session3"]
    target = np.concatenate([calibration, test])
    sources = ("session1", "session2") if source_name == "sessions12" else ("session2",)
    ordered = tuple(experiment.ordered(domains[name]) for name in sources)
    model, draw = task["model"], task["draw"]
    weight = settings.weights[0]

    def inputs(history):
        if model == "cnn":
            return cnn_inputs(experiment, "standardise", ordered, target, history)
        return causal_matrix(experiment.matrix, ordered, target, history)

    initial = inputs(len(calibration))
    if model == "cnn":
        fitted = fit_cnn(experiment, settings, initial, source, draw, calibration, weight)
    else:
        view = feature_view(initial, experiment.y, experiment.point, model)
        parameters, _, _, _ = S.select_parameters(view, source, 1000 * draw, settings.plan, experiment.point)
        train = np.concatenate([source, calibration])
        weights = np.concatenate([np.ones(len(source)), np.full(len(calibration), weight)])
        fitted = fit_sklearn(initial, experiment.y, model, parameters, train, draw, weights)

    other_points = ~np.isin(experiment.point, experiment.point[calibration])

    def evaluate(values):
        scores, classes = predict(fitted, values, test)
        result = stored_scores(test, scores, classes)
        for name, mask in (
            ("inside", ~experiment.outside),
            ("outside", experiment.outside),
            ("other_points", other_points),
        ):
            result[name] = scores_accuracy(
                scores, classes, test, experiment.y, experiment.pairs, subset=test[mask[test]]
            )
        return {**result, **scores_accuracy(scores, classes, test, experiment.y, experiment.pairs)}

    # Only the later rows use running statistics. The fit uses the fixed calibration statistics.
    return {
        **task,
        "n_train": len(source),
        "n_calibration": len(calibration),
        "initial": evaluate(initial),
        **evaluate(inputs("all")),
    }


def transfer_task(experiment: Experiment, task: dict, settings: Settings) -> dict:
    if task["direction"] in SESSION_THREE_DIRECTIONS:
        return session_three_task(experiment, task, settings)
    source_name, target_name = DIRECTIONS[task["direction"]]
    source, target = experiment.domains[source_name], experiment.domains[target_name]
    model, transform, draw = task["model"], task["transform"], task["draw"]
    inputs = model_inputs(experiment, model, transform, source, target)

    def accuracy(scores, classes, rows, subset=None):
        return scores_accuracy(
            scores, classes, rows, experiment.y, experiment.pairs, subset=subset, outside=experiment.outside
        )

    details = {}
    if model == "cnn":
        parameters = {"width": settings.cnn_width, "learning_rate": settings.cnn_learning_rate}
        fitted = fit_cnn(experiment, settings, inputs, source, draw)
        inner_accuracy, inner_count = None, 0
        details = {k: getattr(fitted, k) for k in ("epochs", "best_epoch", "validation_accuracy")}
    else:
        view = feature_view(inputs, experiment.y, experiment.point, model)
        # The seed of the sweep for a held-out session: draws 0, 1 and 2 repeat the sweep seeds.
        parameters, inner_accuracy, _, inner_count = S.select_parameters(
            view, source, 1000 * draw, settings.plan, experiment.point
        )
        fitted = fit_sklearn(inputs, experiment.y, model, parameters, source, draw)
    scores, classes = predict(fitted, inputs, target)

    later, causal = [], []
    orders = target_orders(experiment, task)
    for order, taps in ((order, taps) for order in ORDERS for taps in settings.causal_taps):
        rows = later_rows(orders[order], taps)
        if not len(rows):
            continue
        entry = {"order": order, "taps": str(taps)}
        later.append({**entry, **accuracy(scores, classes, target, subset=rows)})
        if transform == "standardise":
            changed = model_inputs(experiment, model, transform, source, target, taps, orders[order])
            causal_scores, causal_classes = predict(fitted, changed, rows)
            causal.append(
                {
                    **entry,
                    **accuracy(causal_scores, causal_classes, rows),
                    **stored_scores(rows, causal_scores, causal_classes),
                }
            )

    online = {}
    if settings.online_taps and transform == "standardise":
        online["online"] = online_entries(experiment, task, settings, fitted, (scores, classes))

    few_shot = []
    for count in settings.shots:
        calibration, test = draw_calibration(
            target, experiment.y, experiment.point, count, calibration_generator(task["direction"], draw, count)
        )
        base = accuracy(scores, classes, target, subset=test)
        calibrations = [("weight", w) for w in settings.weights] + ([("head", None)] if model == "cnn" else [])
        for kind, weight in calibrations:
            if kind == "head":
                from touchwood import torch_cnn

                calibrated = torch_cnn.fine_tune_head(fitted, inputs, calibration, experiment.y[calibration], seed=draw)
            elif model == "cnn":
                calibrated = fit_cnn(experiment, settings, inputs, source, draw, calibration, weight)
            else:
                train = np.concatenate([source, calibration])
                sample_weight = np.concatenate([np.ones(len(source)), np.full(len(calibration), weight)])
                calibrated = fit_sklearn(inputs, experiment.y, model, parameters, train, draw, sample_weight)
            calibrated_scores, calibrated_classes = predict(calibrated, inputs, test)
            few_shot.append(
                {
                    "shots": count,
                    "calibration": kind if weight is None else f"{kind} {weight:g}",
                    "n_calibration": len(calibration),
                    **accuracy(calibrated_scores, calibrated_classes, test),
                    **{f"base_{metric}": base[metric] for metric in METRICS},
                    **stored_scores(test, calibrated_scores, calibrated_classes),
                }
            )
    return {
        **task,
        "parameters": parameters,
        "inner_accuracy": inner_accuracy,
        "inner_folds": inner_count,
        **details,
        "n_train": len(source),
        **accuracy(scores, classes, target),
        **stored_scores(target, scores, classes),
        "later": later,
        "causal": causal,
        **online,
        "few_shot": few_shot,
    }


def reference_folds(y: np.ndarray, point: np.ndarray, rows: np.ndarray, outer_folds: int, seed: int) -> list:
    """Outer folds of the sweep on `rows` alone, grouped by tap point, as row indices."""
    folds = min(outer_folds, int(np.bincount(y[rows]).max()), len(np.unique(point[rows])))
    return [(rows[a], rows[b]) for a, b in S.make_folds(y[rows], point[rows], folds, seed)]


def reference_task(experiment: Experiment, task: dict, settings: Settings) -> dict:
    """One outer fold of the in-session cross-validation of the sweep on one domain."""
    rows = experiment.domains[task["domain"]]
    model, seed, fold = task["model"], task["seed"], task["fold"]
    plan = settings.plan
    train, test = reference_folds(experiment.y, experiment.point, rows, plan.outer_folds, seed)[fold]
    if model == "cnn":
        inputs = cnn_inputs(experiment, "none", train)
        parameters = {"width": settings.cnn_width, "learning_rate": settings.cnn_learning_rate}
        inner_accuracy = None
        fitted = fit_cnn(experiment, settings, inputs, train, seed)
    else:
        inputs = experiment.matrix
        view = feature_view(inputs, experiment.y, experiment.point, model)
        parameters, inner_accuracy, _, _ = S.select_parameters(view, train, 1000 * seed + fold, plan, experiment.point)
        fitted = fit_sklearn(inputs, experiment.y, model, parameters, train, seed)
    scores, classes = predict(fitted, inputs, test)
    return {
        **task,
        "parameters": parameters,
        "inner_accuracy": inner_accuracy,
        "n_train": len(train),
        **scores_accuracy(scores, classes, test, experiment.y, experiment.pairs, outside=experiment.outside),
        **stored_scores(test, scores, classes),
    }


# --------------------------------------------------------------------------- tasks and workers


def task_key(task: dict) -> str:
    if task["kind"] == "transfer":
        return f"transfer/{task['boards']}/{task['direction']}/{task['transform']}/{task['model']}/draw{task['draw']}"
    return f"reference/{task['boards']}/{task['domain']}/{task['model']}/seed{task['seed']}-fold{task['fold']}"


def build_tasks(
    experiments: dict[str, Experiment],
    plan: S.Plan,
    *,
    directions: tuple[str, ...],
    transforms: tuple[str, ...],
    models: tuple[str, ...],
    draws: int,
    reference_seeds: int,
) -> list[dict]:
    """Transfer tasks, then reference tasks, for each board set. The longest tasks come first."""
    tasks = []
    for boards, experiment in experiments.items():
        usable = available_directions(experiment, directions)
        tasks += [
            {"kind": "transfer", "boards": boards, "direction": d, "transform": t, "model": m, "draw": draw}
            for m in models
            for d in usable
            for t in transforms
            if m != "cnn" or t in CNN_TRANSFORMS
            for draw in range(draws)
        ]
        for domain in sorted({DIRECTIONS[d][1] for d in usable}):
            rows = experiment.domains[domain]
            for seed in range(reference_seeds):
                count = len(reference_folds(experiment.y, experiment.point, rows, plan.outer_folds, seed))
                tasks += [
                    {"kind": "reference", "boards": boards, "domain": domain, "model": m, "seed": seed, "fold": f}
                    for m in models
                    for f in range(count)
                ]
    return sorted(tasks, key=lambda t: TASK_ORDER.index(t["model"]))


@dataclass
class _Worker:
    experiments: dict[str, Experiment] = field(default_factory=dict)
    settings: Settings | None = None
    output: Path | None = None


_WORKER = _Worker()


def _initialise(experiments: dict[str, Experiment], settings: Settings, output: Path) -> None:
    _WORKER.experiments, _WORKER.settings, _WORKER.output = experiments, settings, output


def unit_path(output: Path, task: dict) -> Path:
    return Path(output) / "units" / f"{task_key(task)}.json"


def read_unit(path: Path) -> dict | None:
    """The result in a file, or None if the file is missing, partial or corrupt."""
    try:
        result = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return result if isinstance(result, dict) and "single" in result else None


def run_task(task: dict) -> tuple[str, float, str | None]:
    """Run one task in a worker and write its file. Returns (key, seconds, error text or None)."""
    started = time.perf_counter()
    try:
        function = transfer_task if task["kind"] == "transfer" else reference_task
        result = function(_WORKER.experiments[task["boards"]], task, _WORKER.settings)
        result["seconds"] = time.perf_counter() - started
        S.write_result(unit_path(_WORKER.output, task), result)
    except Exception as error:  # noqa: BLE001 - one failed task must not stop the others
        return task_key(task), time.perf_counter() - started, f"{type(error).__name__}: {error}"
    return task_key(task), time.perf_counter() - started, None


def run_tasks(tasks: list[dict], workers: int, initargs: tuple, log=print) -> list[str]:
    """Run the tasks without a valid file. Returns the keys of the failed tasks."""
    output = initargs[-1]
    todo = [t for t in tasks if read_unit(unit_path(output, t)) is None]
    log(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done, {len(todo)} to run, {workers} worker(s)")
    failed, done, started = [], 0, time.monotonic()

    def finished(key: str, seconds: float, error: str | None) -> None:
        nonlocal done
        if error:
            failed.append(key)
            log(f"FAILED {key}: {error}")
            return
        done += 1
        if done % 20 == 0 or done == len(todo):
            elapsed = time.monotonic() - started
            log(f"[{done}/{len(todo)}] last {key} {seconds:.1f} s, elapsed {elapsed:.0f} s")

    if workers <= 1:
        _initialise(*initargs)
        for task in todo:
            finished(*run_task(task))
        return failed
    # Spawned workers: a fork after the parent starts OpenMP threads can deadlock.
    with ProcessPoolExecutor(
        min(workers, max(len(todo), 1)),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialise,
        initargs=initargs,
    ) as pool:
        queue, running = iter(todo), set()
        while True:
            while len(running) < 2 * workers:
                task = next(queue, None)
                if task is None:
                    break
                running.add(pool.submit(run_task, task))
            if not running:
                return failed
            complete, running = wait(running, return_when=FIRST_COMPLETED)
            for future in complete:
                finished(*future.result())


# --------------------------------------------------------------------------- report


def read_units(output: Path) -> list[dict]:
    """Every valid unit, without the per-tap scores (the report does not need them)."""
    units = []
    for path in sorted((Path(output) / "units").glob("**/*.json")):
        unit = read_unit(path)
        if unit is None:
            continue
        for entry in [unit, *unit.get("causal", []), *unit.get("online", []), *unit.get("few_shot", [])]:
            entry.pop("rows", None)
            entry.pop("scores", None)
        units.append(unit)
    return units


def mean_std(values) -> str:
    values = np.array([v for v in values if v is not None], dtype=float) * 100.0
    values = values[np.isfinite(values)]
    if not len(values):
        return "-"
    if len(values) == 1:
        return f"{values[0]:.1f}"
    return f"{values.mean():.1f} ± {values.std(ddof=1):.1f}"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def tables(units: list[dict]):
    """The unit results as pandas data frames: transfer, later taps, causal, few-shot and reference."""
    import pandas as pd

    identity = ("boards", "direction", "transform", "model", "draw")
    values = (*METRICS, *COUNTS)
    transfers = [u for u in units if u["kind"] == "transfer"]

    def entries(key: str):
        return pd.DataFrame([{**{k: u[k] for k in identity}, **entry} for u in transfers for entry in u[key]])

    transfer = pd.DataFrame([{k: u[k] for k in (*identity, *values)} for u in transfers])
    reference = pd.DataFrame(
        [
            {k: u[k] for k in ("boards", "domain", "model", "seed", "fold", *values)}
            for u in units
            if u["kind"] == "reference"
        ]
    )
    return transfer, entries("later"), entries("causal"), entries("few_shot"), reference


def where(frame, **values):
    """The rows of a data frame with these column values. An empty frame stays empty."""
    if frame.empty:
        return frame
    for column, value in values.items():
        frame = frame[frame[column] == value]
    return frame


def reference_values(reference, boards: str, domain: str, model: str) -> dict[str, float | None]:
    """Mean accuracy (percent) of the in-session reference for each metric: all test taps or pairs of the
    folds of each seed, then the mean over the seeds."""
    part = where(reference, boards=boards, domain=domain, model=model)
    result = dict.fromkeys(METRICS)
    if part.empty:
        return result
    for metric, count in zip(METRICS, COUNTS):
        per_seed = []
        for _, seed in part.groupby("seed"):
            used = seed[seed[count] > 0]
            if len(used):
                per_seed.append((used[metric].astype(float) * used[count]).sum() / used[count].sum())
        if per_seed:
            result[metric] = 100 * float(np.mean(per_seed))
    return result


def percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def plot_few_shot(few_shot, transfer, reference, boards: str, setup: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order
    directions = [d for d in DIRECTIONS if d in set(few_shot.direction)]
    models = [m for m in MODELS if m in set(few_shot.model)]
    weights = [f"weight {w:g}" for w in sorted(setup["weights"])]
    figure, axes = plt.subplots(
        len(models), len(directions), figsize=(4.2 * len(directions), 3.6 * len(models)), sharey=True, squeeze=False
    )
    shots = sorted(set(few_shot.shots))
    positions = {0: 0, **{s: i + 1 for i, s in enumerate(shots)}}
    for r, model in enumerate(models):
        for c, direction in enumerate(directions):
            axis = axes[r, c]

            def line(transform, calibration, axis=axis, direction=direction, model=model, **style):
                part = where(few_shot, direction=direction, model=model, transform=transform, calibration=calibration)
                if part.empty:
                    return
                base = where(transfer, direction=direction, model=model, transform=transform)
                means = [100 * base.single.mean()] + [100 * part[part.shots == s].single.mean() for s in shots]
                axis.plot([positions[s] for s in [0, *shots]], means, **style)

            for colour, transform in zip(colours, TRANSFORMS):
                title = TRANSFORM_TITLES[transform]
                line(transform, weights[-1], color=colour, linewidth=2, marker="o", markersize=5, label=title)
                line(transform, "head", color=colour, linewidth=1.5, linestyle="-.", label=f"{title}, head only")
            if len(weights) > 1:
                line("none", weights[0], color="#666666", linewidth=1.5, linestyle="--", label=f"none, {weights[0]}")
            target = DIRECTIONS[direction][1]
            in_session = reference_values(reference, boards, target, model)["single"]
            if in_session is not None:
                axis.axhline(in_session, color="#191919", linestyle=":", linewidth=1, label="in-session reference")
            axis.set_xticks(list(positions.values()), [str(s) for s in positions])
            axis.grid(axis="y", color="#e0e0e0", linewidth=0.8)
            axis.set_axisbelow(True)
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
            if r == 0:
                axis.set_title(direction.replace("_", " "), fontsize=10)
            if r == len(models) - 1:
                axis.set_xlabel("calibration taps per zone (k)")
            if c == 0:
                axis.set_ylabel(f"{model}: single-tap accuracy (%)")
    handles = {}
    for axis in axes.flat:
        handles.update(dict(zip(*reversed(axis.get_legend_handles_labels()))))
    figure.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, frameon=False, fontsize=9)
    figure.suptitle(
        f"Boards {boards}: few-shot calibration, {weights[-1]}, mean of {setup['draws']} draws "
        "(k = 0: whole target domain)",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0.1, 1, 0.96))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def report_introduction(setup: dict, models: list[str]) -> list[str]:
    lines = ["# Session transfer of the tap models", ""]
    if setup["quick"]:
        lines += ["**This is a laptop check with `--quick`, not a result.**", ""]
    cnn = ""
    if "cnn" in models:
        cnn = (
            f" `cnn`: width {setup['cnn_width']:g}, learning rate {setup['cnn_learning_rate']:g}, "
            f"at most {setup['cnn_epochs']} epochs."
        )
        if setup.get("cnn_second_training"):
            cnn += (
                f" Second training from the best epoch: learning rate {S.CNN_FINE_TUNING_LEARNING_RATE:g}, "
                f"at most {S.CNN_FINE_TUNING_EPOCHS} epochs."
            )
    return lines + [
        (
            f"Data: `{setup['data']}`. Microphone and IMU, time differences, 4 x 2 zones (chance level 12.5 %), "
            f"knuckle taps (`finger=knuckle` for session 1). Models: {', '.join(models)}.{cnn}"
        ),
        "",
        f"Normalisation of the time differences: `{setup.get('time_difference_normalisation', 'none')}`.",
        "",
        (
            f"Each transfer value is the mean ± standard deviation over {setup['draws']} draws (the model seed and the "
            "calibration taps). The in-session reference is the cross-validation of the sweep on the target domain "
            f"alone ({setup['reference_seeds']} seed(s), grouped by tap point). Double tap: the two taps of a pair "
            f"(`tap_pair`), mean of the class probabilities. Outside the band: tap points more than {BAND_CM:g} cm "
            "from each internal zone border. Accuracies in percent."
        ),
        "",
        (
            "`standardise` and the other per-domain methods use every tap of the target domain without labels, also "
            "the test taps (transductive setting). The causal statistics use no later tap."
        ),
        "",
    ]


def transfer_section(boards: str, transfer, reference, setup: dict) -> list[str]:
    models = [m for m in MODELS if m in set(transfer.model)]
    lines = ["### Without calibration", ""]
    for direction in [d for d in DIRECTIONS if d in set(transfer.direction)]:
        source, target = DIRECTIONS[direction]
        rows = []
        for model in models:
            for transform in [t for t in TRANSFORMS if t in set(where(transfer, model=model)["transform"])]:
                part = where(transfer, direction=direction, model=model, transform=transform)
                rows.append([model, TRANSFORM_TITLES[transform]] + [mean_std(part[metric]) for metric in METRICS])
            values = reference_values(reference, boards, target, model)
            rows.append([model, "in-session reference (target alone)"] + [percent(values[m]) for m in METRICS])
        part = where(transfer, direction=direction)
        first = part.iloc[0]
        lines += [
            f"#### {direction}: train on `{source}`, test on `{target}`",
            "",
            (
                f"{int(first.n_test)} test taps, {int(first.n_pairs)} test pairs. Outside the band: "
                f"{int(first.band_n_test)} taps, {int(first.band_n_pairs)} pairs."
            ),
            "",
            markdown_table(["Model", "Method", *[METRIC_TITLES[m] for m in METRICS]], rows),
            "",
        ]
        check = where(transfer, direction=direction, model="rf", transform="none")
        if boards == "ABC" and direction in ("session2_to_session1", "session1_to_session2") and len(check):
            check = check[check.draw < 3]
            lines += [
                (
                    f"Comparison with the sweep: `rf`, no adaptation, draws 0-2: {100 * check.single.mean():.1f} %. "
                    "Without `--quick`, these are the units of `sweep.py --test-session` for this configuration "
                    "and the seeds 0-2."
                ),
                "",
            ]
    return lines


def causal_section(transfer, later, causal, setup: dict) -> list[str]:
    if causal.empty:
        return []
    lines = [
        "### Causal standardisation",
        "",
        (
            "The statistics of the target domain come from the first N taps of an order of its taps. `all`: each tap "
            f"uses all taps before it, scored after the first {RUNNING_FIRST} taps. The accuracy uses only the later "
            "taps. `recording` order is the order of the takes, which visits the points in row-major order. `random` "
            "order, one for each draw, spreads the first taps over the table. Each row of one order and N has the "
            "same test taps."
        ),
        "",
    ]
    methods = (
        ("no adaptation", later, "none"),
        ("transductive", later, "standardise"),
        ("causal", causal, "standardise"),
    )
    for direction in [d for d in DIRECTIONS if d in set(causal.direction)]:
        rows = []
        for model in [m for m in MODELS if m in set(causal.model)]:
            for order, taps in ((order, str(taps)) for order in ORDERS for taps in setup["causal_taps"]):
                for title, frame, transform in methods:
                    part = where(frame, direction=direction, model=model, transform=transform, order=order, taps=taps)
                    if part.empty:
                        continue
                    count = int(part.n_test.iloc[0])
                    rows.append([model, order, taps, str(count), title] + [mean_std(part[m]) for m in METRICS])
        header = ["Model", "Order", "N", "Test taps", "Standardisation", *[METRIC_TITLES[m] for m in METRICS]]
        lines += [f"#### {direction}", "", markdown_table(header, rows), ""]
    return lines


def online_table(units: list[dict]):
    """The online results of the units as one pandas data frame."""
    import pandas as pd

    identity = ("boards", "direction", "model", "draw")
    return pd.DataFrame([{**{k: u[k] for k in identity}, **entry} for u in units for entry in u.get("online", [])])


def online_section(online, setup: dict) -> list[str]:
    if online.empty:
        return []
    lines = [
        "### Online adaptation",
        "",
        (
            "The target statistics start from the first N taps of an order. `confident`: a later tap updates them only "
            "if its highest class probability is more than the threshold. `weighted`: the update has the weight of "
            "that probability. `running`: every tap updates them. `first N taps only`: no update. `Used` is the "
            "mean percentage of the taps after the first N that update the statistics. `Weight` is the mean weight of "
            "these later taps (1 for `running`, 0 for `first N taps only`). A tap with a small weight changes the statistics a little. The "
            "probabilities of rf and cnn have different scales, so the same threshold does not select the same "
            "taps for the two models. All rows of one order and N "
            "have the same test taps."
        ),
        "",
    ]
    for direction in [d for d in DIRECTIONS if d in set(online.direction)]:
        rows = []
        part = where(online, direction=direction)
        for model in [m for m in MODELS if m in set(part.model)]:
            for order, taps in ((order, str(taps)) for order in ORDERS for taps in setup["online_taps"]):
                same = where(part, model=model, order=order, taps=taps)
                for method, title in ONLINE_METHODS.items():
                    chosen = where(same, method=method)
                    if chosen.empty:
                        continue
                    thresholds = sorted(set(chosen.threshold.dropna())) or [None]
                    for threshold in thresholds:
                        values = chosen if threshold is None else chosen[chosen.threshold == threshold]
                        used = values.update_fraction.dropna()
                        weight = values.update_weight.dropna() if "update_weight" in values else used.iloc[:0]
                        rows.append(
                            [model, order, taps, str(int(values.n_test.iloc[0])), title]
                            + ["-" if threshold is None else f"{threshold:g}"]
                            + ["-" if not len(used) else f"{100 * used.astype(float).mean():.1f}"]
                            + ["-" if not len(weight) else f"{weight.astype(float).mean():.2f}"]
                            + [mean_std(values[m]) for m in METRICS]
                        )
        header = ["Model", "Order", "N", "Test taps", "Statistics", "Threshold", "Used", "Weight"]
        header += [METRIC_TITLES[m] for m in METRICS]
        lines += [f"#### {direction}", "", markdown_table(header, rows), ""]
    return lines


def few_shot_section(boards: str, transfer, few_shot, setup: dict, figure: str) -> list[str]:
    if few_shot.empty:
        return []
    shots = sorted(set(few_shot.shots))
    lines = [
        "### Few-shot calibration",
        "",
        (
            "k labelled taps per zone of the target domain calibrate the model. `weight w`: the taps join the "
            "training taps with the weight w (`cnn` repeats them w times). `head`: the head of the source `cnn` "
            "trains on these taps only. In each zone, the calibration taps come from k different tap points. The "
            "test taps are the target taps of the other points, so the test set changes with each draw and each k. "
            "The column `gain` is the mean difference between the calibrated model and the model without "
            "calibration on the same test taps, at the largest k. The same draw gives the same calibration taps to "
            "every method and model."
        ),
        "",
        f"![Few-shot calibration, boards {boards}]({figure})",
        "",
    ]
    calibrations = [f"weight {w:g}" for w in sorted(setup["weights"])] + ["head"]
    for metric in METRICS:
        lines += [f"#### Accuracy, {METRIC_TITLES[metric]}", ""]
        for direction in [d for d in DIRECTIONS if d in set(few_shot.direction)]:
            header = ["Model", "Method", "Calibration", "k = 0"] + [f"k = {s}" for s in shots]
            header.append(f"gain at k = {shots[-1]}")
            rows = []
            for model in [m for m in MODELS if m in set(few_shot.model)]:
                for transform in [t for t in TRANSFORMS if t in set(where(few_shot, model=model)["transform"])]:
                    base = where(transfer, direction=direction, model=model, transform=transform)
                    for calibration in calibrations:
                        part = where(
                            few_shot, direction=direction, model=model, transform=transform, calibration=calibration
                        )
                        if part.empty:
                            continue
                        last = part[part.shots == shots[-1]].dropna(subset=[metric, f"base_{metric}"])
                        gain = 100 * (last[metric] - last[f"base_{metric}"]).mean() if len(last) else None
                        rows.append(
                            [model, TRANSFORM_TITLES[transform], calibration, mean_std(base[metric])]
                            + [mean_std(part[part.shots == s][metric]) for s in shots]
                            + ["-" if gain is None else f"{gain:+.1f}"]
                        )
            lines += [f"##### {direction}", "", markdown_table(header, rows), ""]
    return lines


def session_three_report(output: Path, setup: dict, units: list[dict]) -> Path:
    import pandas as pd

    if not units:
        raise ValueError(f"no transfer result under {output / 'units'}")
    rows = []
    for unit in units:
        identity = {key: unit[key] for key in ("boards", "direction", "model", "draw", "n_train", "n_calibration")}
        for statistics, result in (("initial", unit["initial"]), ("running", unit)):
            for band in ("all", "inside", "outside", "other_points"):
                values = result if band == "all" else result[band]
                rows.append(
                    {
                        **identity,
                        "statistics": statistics,
                        "band": band,
                        **{key: values[key] for key in ("single", "double", "n_test", "n_pairs")},
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "session_three.csv", index=False)
    lines = [
        f"# Transfer to `{setup['session_three']}`",
        "",
        (
            f"Calibration weight {setup['weights'][0]:g}. Accuracy in percent. A dash means no observations. "
            f"Normalisation of the time differences: `{setup.get('time_difference_normalisation', 'none')}`."
        ),
        "Initial uses only the calibration taps. Running also uses every preceding test tap.",
        "The `other_points` rows exclude later taps at calibration points. These taps still update running statistics.",
        f"Inside means at most {BAND_CM:g} cm from an internal border. A double tap needs a complete pair.",
        "",
    ]
    for boards, notes in setup["notes"].items():
        if boards not in setup["calibration_counts"]:
            lines += [f"## Boards {boards}", "", *notes, ""]
    for boards, group in frame.groupby("boards"):
        table = []
        lines += [
            f"## Boards {boards}",
            "",
            f"Calibration taps per zone from z0 to z7: {setup['calibration_counts'][boards]}.",
            "",
            *setup["notes"][boards],
            "",
        ]
        for keys, values in group.groupby(["direction", "model", "statistics", "band"], sort=False):
            table.append(
                [
                    *keys,
                    str(len(values)),
                    str(values.n_test.iloc[0]),
                    mean_std(values.single),
                    str(values.n_pairs.iloc[0]),
                    mean_std(values.double),
                ]
            )
        lines += [
            markdown_table(
                ["Direction", "Model", "Statistics", "Subset", "Draws", "Taps", "Single", "Pairs", "Double"], table
            ),
            "",
        ]
    path = output / "report.md"
    path.write_text("\n".join(lines))
    return path


def write_report(output: Path) -> Path:
    """Write `report.md`, the CSV tables and the figures from the unit files of `output`."""
    output = Path(output)
    setup = json.loads((output / "setup.json").read_text())
    units = read_units(output)
    if "session_three" in setup:
        return session_three_report(output, setup, units)
    frames = tables(units)
    online = online_table(units)
    transfer = frames[0]
    if transfer.empty:
        raise ValueError(f"no transfer result under {output / 'units'}")
    for name, frame in zip(("transfer", "later", "causal", "few_shot", "reference"), frames):
        frame.to_csv(output / f"{name}.csv", index=False)
    if not online.empty:
        online.to_csv(output / "online.csv", index=False)
    models = [m for m in MODELS if m in set(transfer.model)]
    lines = report_introduction(setup, models)
    for boards in [b for b in setup["boards"] if b in set(transfer.boards)]:
        transfer, later, causal, few_shot, reference = (where(frame, boards=boards) for frame in frames)
        lines += [
            f"## Boards {boards}",
            "",
            "Domains (eligible taps):",
            "",
            *[f"- `{name}`: {count} taps" for name, count in setup["domain_taps"][boards].items()],
            *[f"- {note}" for note in setup["notes"][boards]],
            "",
        ]
        figure = f"few_shot_{boards}.png"
        lines += transfer_section(boards, transfer, reference, setup)
        lines += causal_section(transfer, later, causal, setup)
        lines += online_section(where(online, boards=boards), setup)
        lines += few_shot_section(boards, transfer, few_shot, setup, figure)
        if not few_shot.empty:
            plot_few_shot(few_shot, transfer, reference, boards, setup, output / figure)
    lines += [
        "## Files",
        "",
        "- `transfer.csv`: one row per board set, direction, method, model and draw, without calibration;",
        "- `later.csv`: the same on the later taps of each N;",
        "- `causal.csv`: one row per board set, direction, model, draw and N;",
        "- `few_shot.csv`: one row per board set, direction, method, model, draw, k and calibration;",
        "- `reference.csv`: one row per board set, domain, model, seed and fold of the in-session reference;",
        *(
            ["- `online.csv`: one row per board set, direction, model, draw, order, N, method and threshold;"]
            if not online.empty
            else []
        ),
        "- `units/`: one JSON file per task, with the scores of each scored tap;",
        "- `taps-<boards>.json`: the metadata of the rows of the scores;",
        "- `setup.json`: the options of the run.",
        "",
    ]
    path = output / "report.md"
    path.write_text("\n".join(lines))
    return path


# --------------------------------------------------------------------------- command line


def numbers(kind):
    def parse(text: str) -> tuple:
        try:
            values = tuple(dict.fromkeys(kind(v) for v in text.split(",")))
        except ValueError:
            values = ()
        if not values or not all(v > 0 for v in values):
            raise argparse.ArgumentTypeError(f"enter comma-separated positive numbers, not {text!r}")
        return values

    return parse


def names(allowed):
    def parse(text: str) -> tuple[str, ...]:
        values = tuple(dict.fromkeys(v.strip() for v in text.split(",")))
        unknown = sorted(set(values) - set(allowed))
        if unknown:
            raise argparse.ArgumentTypeError(f"unknown: {', '.join(unknown)}. Allowed: {', '.join(allowed)}")
        return values

    return parse


def board_sets(text: str) -> tuple[str, ...]:
    values = tuple(dict.fromkeys(v.strip() for v in text.split(",")))
    if not all(len(v) >= 2 and len(set(v)) == len(v) and v.isalpha() and v.isupper() for v in values):
        raise argparse.ArgumentTypeError(f"enter board sets of two boards or more, for example ABC,ABCD, not {text!r}")
    return values


def thresholds(text: str) -> tuple[float, ...]:
    values = numbers(float)(text)
    if not all(v < 1 for v in values):
        raise argparse.ArgumentTypeError(f"a threshold must be less than 1, not {text!r}")
    return values


def causal_taps(text: str) -> tuple:
    """Comma-separated positive numbers and `all`."""
    parts = [v.strip() for v in text.split(",")]
    values = numbers(int)(",".join(v for v in parts if v != "all")) if set(parts) != {"all"} else ()
    return values + (("all",) if "all" in parts else ())


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(HOST / "data" / "raw"), help="root of the recording sessions")
    parser.add_argument("--output", type=Path, required=True, help="folder of the unit files and the report")
    parser.add_argument("--workers", type=int, default=1, help="worker processes, one thread each")
    parser.add_argument("--quick", action="store_true", help="small run for a laptop check (not a result)")
    parser.add_argument("--boards", type=board_sets, default=("ABC",), help="board sets, for example ABC,ABCD")
    parser.add_argument("--draws", type=int, help="random draws per method (default 10, quick 2)")
    parser.add_argument("--shots", type=numbers(int), help="calibration taps per zone (default 1,2,4,8; quick 1,4)")
    parser.add_argument("--weights", type=numbers(float), help="calibration tap weights (default 1,10; quick 10)")
    parser.add_argument("--reference-seeds", type=int, help="seeds of the in-session reference (default 3, quick 1)")
    parser.add_argument("--causal-taps", type=causal_taps, help="taps of the causal statistics (8,16,32,64,all)")
    parser.add_argument("--online", action="store_true", help="add the online adaptation of `standardise`")
    parser.add_argument("--online-taps", type=numbers(int), default=ONLINE_TAPS, help="initial taps (8,16)")
    parser.add_argument(
        "--online-thresholds",
        type=thresholds,
        default=ONLINE_THRESHOLDS,
        help="confidence thresholds (0.3,0.5,0.7,0.9)",
    )
    parser.add_argument("--models", type=names(MODELS), help="comma-separated: rf, logreg, cnn")
    parser.add_argument("--cnn-width", type=float, default=1.0, help="width of the cnn (default 1)")
    parser.add_argument("--cnn-learning-rate", type=float, default=0.01, help="learning rate of the cnn")
    parser.add_argument("--cnn-epochs", type=int, help="most epochs of the cnn (default 100, quick 30)")
    parser.add_argument(
        "--cnn-second-training",
        action="store_true",
        help="train each cnn again from its best epoch with a lower learning rate. Use another --output",
    )
    parser.add_argument(
        "--time-difference-normalisation",
        choices=TIME_DIFFERENCE_NORMALISATIONS,
        default="none",
        help="time columns of the models: raw differences (none), per-tap normalisation, or both. "
        "Use one --output for each value",
    )
    parser.add_argument(
        "--transforms",
        type=names(TRANSFORMS),
        help=f"{', '.join(TRANSFORMS)} (default: all that the normalisation allows)",
    )
    parser.add_argument("--directions", type=names(tuple(DIRECTIONS)))
    parser.add_argument("--session-three", help="target folder name for the guided calibration experiment")
    parser.add_argument(
        "--last-calibration-stamp", metavar="HHMMSS", help="inclusive time limit for session 3 calibration"
    )
    parser.add_argument("--exclude-guided", action="store_true", help="leave the guided takes of session 2 out")
    parser.add_argument("--report-only", action="store_true", help="write the report from the existing unit files")
    arguments = parser.parse_args(argv)
    if arguments.session_three:
        arguments.directions = arguments.directions or tuple(SESSION_THREE_DIRECTIONS)
        if set(arguments.directions) - SESSION_THREE_DIRECTIONS.keys():
            parser.error("--session-three requires a direction to session 3")
        if arguments.shots:
            parser.error("--session-three uses all the initial zone taps. Omit --shots.")
        if arguments.transforms is not None:
            print("--session-three ignores --transforms and uses standardise", file=sys.stderr)
        if arguments.causal_taps is not None:
            print("--session-three ignores --causal-taps and uses the calibration takes", file=sys.stderr)
        if arguments.online:
            print("--session-three ignores --online and compares fixed and running statistics", file=sys.stderr)
            arguments.online = False
        if arguments.models and "logreg" in arguments.models:
            print("--session-three ignores logreg", file=sys.stderr)
        arguments.shots = ()
        arguments.causal_taps = ()
        arguments.transforms = ("standardise",)
        arguments.reference_seeds = 0
        arguments.models = tuple(m for m in (arguments.models or MODELS) if m != "logreg")
        arguments.weights = arguments.weights or (10.0,)
        if not arguments.models or len(arguments.weights) != 1:
            parser.error("--session-three needs rf or cnn and one calibration weight")
    else:
        if arguments.last_calibration_stamp:
            parser.error("--last-calibration-stamp requires --session-three")
        arguments.models = arguments.models or MODELS
        arguments.causal_taps = arguments.causal_taps or CAUSAL_TAPS
        arguments.directions = arguments.directions or ORIGINAL_DIRECTIONS
        if set(arguments.directions) & SESSION_THREE_DIRECTIONS.keys():
            parser.error("supply the target folder name with --session-three")
    for name, value in DEFAULTS["quick" if arguments.quick else "full"].items():
        if getattr(arguments, name) is None:
            setattr(arguments, name, value)
    if arguments.cnn_epochs is None:
        arguments.cnn_epochs = (S.Plan.quick_plan() if arguments.quick else S.Plan()).cnn_epochs
    offsets = [t for t in TRANSFORMS if t in OFFSET_TRANSFORMS]
    if arguments.transforms is None:
        # A time offset in ms has no meaning without raw differences: leave it out of the default.
        per_tap = arguments.time_difference_normalisation == "per-tap"
        arguments.transforms = tuple(t for t in TRANSFORMS if not (per_tap and t in OFFSET_TRANSFORMS))
    elif arguments.time_difference_normalisation == "per-tap" and set(arguments.transforms) & set(OFFSET_TRANSFORMS):
        selected = [t for t in offsets if t in arguments.transforms]
        parser.error(f"--time-difference-normalisation per-tap has no raw time differences for: {', '.join(selected)}")
    if arguments.draws < 1 or arguments.reference_seeds < 0 or arguments.cnn_epochs < 1:
        parser.error("--draws and --cnn-epochs must be 1 or more and --reference-seeds 0 or more")
    if "cnn" in arguments.models and any(w != int(w) for w in arguments.weights):
        parser.error("cnn repeats the calibration taps: --weights must be integers")
    return arguments


def check_setup(output: Path, setup: dict) -> None:
    """Stop if the output folder holds units of a run with other options."""
    path = output / "setup.json"
    if path.exists():
        previous = json.loads(path.read_text())
        keys = (
            "data",
            "session_three",
            "calibration_counts",
            "quick",
            "boards",
            "draws",
            "shots",
            "weights",
            "reference_seeds",
            "causal_taps",
            "cnn_width",
            "cnn_learning_rate",
            "cnn_epochs",
            "cnn_second_training",
            "exclude_guided",
            "time_difference_normalisation",
            "online_taps",
            "online_thresholds",
            "inner_folds",
            "outer_folds",
        )
        if "session_three" in setup:
            keys += ("domain_taps", "calibration_stamps")
        # A file of an older run has no value for the options that came later: they had their default.
        changed = [k for k in keys if previous.get(k, OLDER_DEFAULTS.get(k)) != setup.get(k, OLDER_DEFAULTS.get(k))]
        if changed:
            raise ValueError(f"{output} holds units with other options ({', '.join(changed)}): use a new --output")
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(setup, indent=2))


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    output = arguments.output
    if arguments.report_only:
        try:
            print(f"report: {write_report(output)}")
        except (OSError, ValueError, KeyError) as error:
            print(f"cannot write the report: {error}", file=sys.stderr)
            return 2
        return 0
    if "cnn" in arguments.models and importlib.util.find_spec("torch") is None:
        print("cnn needs PyTorch: run with `uv run --extra cpu`, or select other --models", file=sys.stderr)
        return 2
    plan = S.Plan.quick_plan() if arguments.quick else S.Plan()
    plan = replace(plan, cnn_epochs=arguments.cnn_epochs)
    print(f"loading {arguments.data}", flush=True)
    started = time.monotonic()
    dataset = S.Dataset(
        *S.load_raw(arguments.data),
        source=arguments.data,
        conditions=("knuckle",),
        condition_aliases={"finger": "knuckle"},
    )
    experiments, notes, calibration_stamps = {}, {}, {}
    for boards in arguments.boards:
        try:
            experiment = build_experiment(
                dataset,
                not arguments.exclude_guided,
                tuple(boards),
                with_windows="cnn" in arguments.models,
                normalisation=arguments.time_difference_normalisation,
            )
            if arguments.session_three:
                add_session_three(experiment, arguments.session_three, arguments.last_calibration_stamp)
            usable = available_directions(experiment, arguments.directions)
            if not usable:
                raise ValueError("no direction has taps in both domains")
        except (ValueError, KeyError) as error:
            if not arguments.session_three:
                print(f"boards {boards}: {error}", file=sys.stderr)
                return 2
            notes[boards] = [f"Skipped boards {boards}. {error}."]
            print(notes[boards][0], file=sys.stderr)
            continue
        experiments[boards] = experiment
        notes[boards] = list(experiment.notes)
        if arguments.session_three:
            stamps = np.asarray(experiment.taps["take_stamp"])[experiment.domains["calibration"]]
            calibration_stamps[boards] = np.unique(stamps).tolist()
            message = f"Calibration stamps: {', '.join(calibration_stamps[boards])}."
            notes[boards].append(message)
            print(f"Boards {boards}. {message}", flush=True)
        skipped = [d for d in arguments.directions if d not in usable]
        if skipped:
            notes[boards].append(f"no taps of these boards in one domain, directions left out: {', '.join(skipped)}")
    del dataset
    if not experiments:
        return 2
    taps = ", ".join(f"{b}: {len(e.y)}" for b, e in experiments.items())
    print(f"loaded in {time.monotonic() - started:.0f} s; eligible taps {taps}", flush=True)
    setup = {
        "data": str(arguments.data),
        "quick": arguments.quick,
        "boards": list(arguments.boards),
        "draws": arguments.draws,
        "shots": list(arguments.shots),
        "weights": list(arguments.weights),
        "reference_seeds": arguments.reference_seeds,
        "causal_taps": list(arguments.causal_taps),
        "cnn_width": arguments.cnn_width,
        "cnn_learning_rate": arguments.cnn_learning_rate,
        "cnn_epochs": arguments.cnn_epochs,
        "cnn_second_training": arguments.cnn_second_training,
        "exclude_guided": arguments.exclude_guided,
        "time_difference_normalisation": arguments.time_difference_normalisation,
        "inner_folds": plan.inner_folds,
        "outer_folds": plan.outer_folds,
        "domain_taps": {b: {name: len(rows) for name, rows in e.domains.items()} for b, e in experiments.items()},
        "notes": notes,
    }
    if arguments.session_three:
        setup["session_three"] = arguments.session_three
        setup["calibration_stamps"] = calibration_stamps
        setup["calibration_counts"] = {
            boards: np.bincount(e.y[e.domains["calibration"]], minlength=8).tolist()
            for boards, e in experiments.items()
        }
    if arguments.online:
        setup["online_taps"] = list(arguments.online_taps)
        setup["online_thresholds"] = list(arguments.online_thresholds)
    try:
        check_setup(output, setup)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    for boards, experiment in experiments.items():
        (output / f"taps-{boards}.json").write_text(json.dumps(experiment.taps))
    tasks = build_tasks(
        experiments,
        plan,
        directions=arguments.directions,
        transforms=arguments.transforms,
        models=arguments.models,
        draws=arguments.draws,
        reference_seeds=arguments.reference_seeds,
    )
    settings = Settings(
        plan,
        arguments.shots,
        arguments.weights,
        arguments.causal_taps,
        arguments.cnn_width,
        arguments.cnn_learning_rate,
        arguments.online_taps if arguments.online else (),
        arguments.online_thresholds,
        arguments.cnn_second_training,
    )
    failed = run_tasks(tasks, arguments.workers, (experiments, settings, output))
    seconds = [u["seconds"] for u in read_units(output)]
    print(f"task time: {sum(seconds) / 3600:.2f} h on one thread, longest task {max(seconds, default=0):.0f} s")
    print(f"report: {write_report(output)}")
    print(f"total {time.monotonic() - started:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
