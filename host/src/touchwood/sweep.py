"""Sweep of tap-localisation models with nested cross-validation.

A *configuration* is a board subset, a sensor choice, the use of time differences, a zone grid
and a model. A *unit of work* is a configuration, a seed and an outer fold, held-out session or held-out condition.
Each unit writes one JSON file, so a stopped job restarts and continues (see `run`).

Nested cross-validation: the outer folds measure the accuracy. The inner folds, built from the
training part of one outer fold only, choose the hyperparameters. All folds are grouped by tap
point (the taps of one square never sit on both sides of a split) and stratified by zone where
possible. When every zone holds a single point (the 16 x 8 grid), grouping by point would hide
every test zone from the training set. The folds then group by tap (see `ConfigurationData.grouping`).
With a held-out session or condition, the inner folds and the CNN validation set use only the training taps.

The data access is in `load_raw`. It is the only function to change when the loader changes.

The data loader and feature preparation use NumPy. A worker imports a training backend
when it runs a CNN unit.
"""

from __future__ import annotations

import itertools
import json
import multiprocessing
import os
import platform
import re
import sys
import time
import warnings
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from functools import cached_property, partial
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .features import (
    AUDIO_LEN,
    IMU_LEN,
    LOGE_SCALE,
    audio_features,
    imu_features,
    prepare,
    time_differences,
    time_inputs,
)
from .taps import CONFIDENCE_LEVELS, confidence_mask

if TYPE_CHECKING:
    from .torch_cnn import Inputs, TrainingResult

POINT_GRID = (16, 8)  # columns and rows of the tap points (host/DATASET.md)
TABLE_CM = (160.0, 80.0)  # width (x, columns) and depth (y, rows) of the table (host/DATASET.md)
SENSORS = ("microphone", "imu", "both")
# The hybrid CNN models are not in the default list: with the PyTorch trainer, `cnn` is better (see RESULTS.md).
DEFAULT_MODELS = ("knn", "rf", "logreg", "linsvm", "cnn", "cnn_aug", "riemann")
MODELS = (*DEFAULT_MODELS, "cnn_hybrid", "cnn_hybrid_aug", "cnn_points", "cnn_hybrid_points")
CNN_MODELS = ("cnn", "cnn_aug", "cnn_hybrid", "cnn_hybrid_aug", "cnn_points", "cnn_hybrid_points")
CNN_BACKENDS = ("torch", "keras")
DEFAULT_CNN_BACKEND = "torch"
HYBRID_MODELS = ("cnn_hybrid", "cnn_hybrid_aug", "cnn_hybrid_points")
AUGMENTED_MODELS = ("cnn_aug", "cnn_hybrid_aug")
POINT_MODELS = ("cnn_points", "cnn_hybrid_points")
RESULT_SCHEMA = 1
# The training sets are small (about 200 taps): a batch of 32 gives too few steps per epoch for the
# CNN to leave chance level before early stopping ends the training.
CNN_BATCH_SIZE = 16
CNN_PATIENCE = 15
CNN_EPOCHS = 100
# The second training of the CNN starts from trained weights: a tenth of the first learning rate.
CNN_FINE_TUNING_LEARNING_RATE = 0.001
CNN_FINE_TUNING_EPOCHS = 50
# One fold of up to this many folds is the validation set that stops the CNN early: about 17 percent of the fit
# taps when every zone has 6 taps or more. With fewer taps per zone there are fewer folds, so the share is larger.
CNN_VALIDATION_FOLDS = 6
# Strengths of the training-only augmentation. Values are deliberately fixed for the sweep.
AUGMENT_AUDIO_SHIFT_SAMPLES = 32
AUGMENT_IMU_SHIFT_SAMPLES = 2
AUGMENT_FORCE_DB = 6.0
AUGMENT_BOARD_GAIN_DB = 1.5
AUGMENT_NOISE_SNR_DB = (20.0, 40.0)
AUGMENT_TIME_JITTER_MS = 0.1
# Covariances of `riemann`. The audio covariance of a time-delay embedding has eigenvalues down to a few
# millionths of its mean eigenvalue, and the IMU axes differ in variance by a factor of 1000. So the
# shrinkage is very small, and its target is the diagonal, which keeps the scale of each axis. The floor
# (in squared raw counts) keeps the matrix positive definite when a window or an axis is constant.
RIEMANN_AUDIO_LAGS = 8
RIEMANN_SHRINKAGE = 1e-6
RIEMANN_FLOOR = 1e-6

# Hyperparameters of each model. The inner loop tries every combination.
GRIDS: dict[str, dict[str, list]] = {
    "knn": {"n_neighbors": [1, 3, 5, 9], "weights": ["uniform", "distance"]},
    "rf": {"max_features": ["sqrt", 0.3], "min_samples_leaf": [1, 3]},
    "logreg": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "linsvm": {"C": [0.001, 0.01, 0.1, 1.0, 10.0]},
    **{model: {"width": [0.5, 1.0], "learning_rate": [0.001, 0.003]} for model in CNN_MODELS},
    "riemann": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
}
# Grids of `--quick`: a laptop check, not a result.
QUICK_GRIDS: dict[str, dict[str, list]] = {
    "knn": {"n_neighbors": [1, 5], "weights": ["uniform", "distance"]},
    "rf": {"max_features": ["sqrt"], "min_samples_leaf": [1, 3]},
    "logreg": {"C": [0.1, 10.0]},
    "linsvm": {"C": [0.01, 1.0]},
    **{model: {"width": [0.5], "learning_rate": [0.001, 0.003]} for model in CNN_MODELS},
    "riemann": {"C": [0.1, 10.0]},
}

# One-thread fit times on a laptop. Each pair is a fixed cost and a cost per unit of `fit_scale`.
# The PyTorch estimates use 40 training epochs, the length of the local hybrid parity fit.
# See host/cluster/README.md for the measurements and extrapolation.
TORCH_ESTIMATE_EPOCHS = 40
SECONDS_PER_FIT = {
    "knn": (0.002, 0.0005),
    "rf": (0.14, 0.03),
    "logreg": (0.01, 0.001),
    "linsvm": (0.003, 0.005),
    "riemann": (0.015, 0.001),
    "cnn": (0.5, 39.0),
    "cnn_aug": (0.5, 45.3),
    "cnn_hybrid": (0.5, 39.0),
    "cnn_hybrid_aug": (0.5, 73.0),
    "cnn_points": (0.5, 36.0),
    "cnn_hybrid_points": (0.5, 36.0),
}
KERAS_SECONDS_PER_FIT = {
    "cnn": (2.5, 2.6),
    "cnn_aug": (3.6, 3.8),
    "cnn_hybrid": (2.4, 2.6),
    "cnn_hybrid_aug": (3.8, 4.2),
    "cnn_points": (2.5, 2.8),
    "cnn_hybrid_points": (2.4, 2.8),
}
# Measured Keras cost at fraction f relative to fraction 1: the first value plus the second times f.
# A quarter of the taps took about three quarters of the time because graph tracing took the same
# time and early stopping took more epochs. This can overestimate partial training with PyTorch.
CNN_FRACTION_COST = (0.7, 0.3)
# Cost of a unit relative to the 4 x 2 grid: more zones make the linear models and the forest
# slower. The 16 x 8 grid has no inner selection (see `inner_folds`), so it is cheap.
ZONE_COST = {(4, 2): 1.0, (8, 4): 2.0, (16, 8): 0.1}


# --------------------------------------------------------------------------- plan and units


def holdout_for(test_session: str | None, test_condition: str | None) -> tuple[str, str] | None:
    if test_session is not None and test_condition is not None:
        raise ValueError("a held-out session and a held-out condition cannot be combined")
    if test_session is not None:
        return "session", test_session
    if test_condition is not None:
        return "condition", test_condition
    return None


@dataclass(frozen=True)
class Plan:
    """The options that define the work list. Every shard must use the same plan."""

    outer_folds: int = 5
    inner_folds: int = 3
    seeds: tuple[int, ...] = (0, 1, 2)
    cnn_epochs: int = CNN_EPOCHS
    quick: bool = False
    train_fractions: tuple[float, ...] = (1.0,)
    test_session: str | None = None
    test_condition: str | None = None
    cnn_widths: tuple[float, ...] | None = None
    cnn_learning_rates: tuple[float, ...] | None = None
    cnn_backend: str = DEFAULT_CNN_BACKEND
    # Store the class scores of every test tap in the result files. This does not change the work list.
    save_scores: bool = False
    # Do not train on the taps whose point is at most this many cm from an internal zone border.
    train_exclude_band: float | None = None
    # Folder that receives the final fit of each CNN unit, for export. This does not change the work list.
    save_fits: str | None = None

    def __post_init__(self) -> None:
        if self.cnn_backend not in CNN_BACKENDS:
            raise ValueError(f"unknown CNN backend: {self.cnn_backend}")
        if self.save_fits is not None and (not self.save_scores or self.cnn_backend != "torch"):
            raise ValueError("saved fits require the test scores and the PyTorch backend")
        holdout = holdout_for(self.test_session, self.test_condition)
        if holdout is not None and self.train_fractions != (1.0,):
            raise ValueError(f"a held-out {holdout[0]} requires the full training set")

    @staticmethod
    def quick_plan() -> Plan:
        return Plan(outer_folds=3, inner_folds=2, seeds=(0,), cnn_epochs=30, quick=True)

    @property
    def cnn_grid(self) -> dict[str, list]:
        return self.parameter_grid("cnn")

    def parameter_grid(self, model: str) -> dict[str, list]:
        grid = (QUICK_GRIDS if self.quick else GRIDS)[model].copy()
        if model in CNN_MODELS:
            if self.cnn_widths is not None:
                grid["width"] = list(self.cnn_widths)
            if self.cnn_learning_rates is not None:
                grid["learning_rate"] = list(self.cnn_learning_rates)
        return grid


@dataclass(frozen=True)
class Configuration:
    boards: tuple[str, ...]
    sensors: str
    time_differences: bool
    zones: tuple[int, int]
    model: str
    train_fraction: float = 1.0
    # One of `features.TIME_DIFFERENCE_NORMALISATIONS`. Always "none" without time differences.
    time_difference_normalisation: str = "none"

    @property
    def key(self) -> str:
        time_part = "time" if self.time_differences else "notime"
        if self.time_difference_normalisation != "none":
            # No hyphen: a hyphen separates the parts of the key.
            time_part += "_" + self.time_difference_normalisation.replace("-", "_")
        base = f"{''.join(self.boards)}-{self.sensors}-{time_part}-{self.zones[0]}x{self.zones[1]}-{self.model}"
        return base if self.train_fraction == 1.0 else f"{base}-fraction{self.train_fraction:g}"

    @property
    def uses_microphone(self) -> bool:
        return self.sensors in ("microphone", "both")

    @property
    def uses_imu(self) -> bool:
        return self.sensors in ("imu", "both")


@dataclass(frozen=True)
class Unit:
    """The configuration, seed and outer fold, session or condition of one result file."""

    configuration: Configuration
    seed: int
    fold: int | None
    test_session: str | None = None
    test_condition: str | None = None

    @property
    def key(self) -> str:
        holdout = holdout_for(self.test_session, self.test_condition)
        if holdout is not None:
            kind, name = holdout
            return f"{self.configuration.key}/seed{self.seed}-test-{kind}-{quote(name, safe='')}"
        return f"{self.configuration.key}/seed{self.seed}-fold{self.fold}"

    def path(self, output: Path) -> Path:
        return Path(output) / f"{self.key}.json"


def parse_zones(text: str) -> tuple[int, int]:
    columns, rows = (int(n) for n in text.lower().split("x"))
    return columns, rows


def expand_grid(grid: dict[str, list]) -> list[dict]:
    """Every combination of a hyperparameter grid, in a fixed order."""
    names = list(grid)
    return [dict(zip(names, values)) for values in itertools.product(*(grid[n] for n in names))]


def parameter_combinations(model: str, plan: Plan) -> list[dict]:
    return expand_grid(plan.parameter_grid(model))


class MissingDataError(ValueError):
    """A requested sensor or time difference is not in the data."""


class TapSelectionMismatch(ValueError):
    """A result folder contains files written with different tap selection options."""


class CNNGridMismatch(ValueError):
    """A result folder contains files written with a different CNN grid."""


class TrainBandMismatch(ValueError):
    """A result folder contains files written with a different training band."""


class CNNBackendMismatch(ValueError):
    """A result folder contains files written with a different CNN backend."""


class CNNBackendUnavailable(RuntimeError):
    """The selected CNN backend is missing."""


def tap_selection_options(metadata: dict) -> dict:
    """Read the recorded selection options, using the defaults for older results."""
    conditions = metadata.get("conditions")
    selection = {
        "conditions": sorted(set(conditions)) if conditions is not None else None,
        "condition_aliases": metadata.get("condition_aliases", {}),
        "min_confidence": metadata.get("min_confidence", "low"),
    }
    if extra := metadata.get("train_extra_conditions"):
        selection["train_extra_conditions"] = sorted(set(extra))
    return selection


@dataclass
class Grid:
    """The configurations of a sweep, and the ones left out with the reason.

    `missing` counts the configurations that the data cannot support (no IMU windows, no onset
    times). `excluded` counts the configurations that a rule of the sweep leaves out.
    """

    configurations: list[Configuration]
    missing: dict[str, int] = field(default_factory=dict)
    excluded: dict[str, int] = field(default_factory=dict)

    def check_complete(self) -> None:
        """Raise `MissingDataError` if the data cannot support a requested configuration."""
        if self.missing:
            lines = [f"  {count} configuration(s): {reason}" for reason, count in self.missing.items()]
            raise MissingDataError(
                "the data lacks what some requested configurations need:\n"
                + "\n".join(lines)
                + "\nRequest fewer sensors (--sensors, --time-differences) or give --skip-missing to leave them out."
            )


def cnn_exclusion(zones: tuple[int, int]) -> str:
    return (
        f"cnn on the zone grid {zones[0]}x{zones[1]}: each zone is one point, so the training set holds "
        "one tap per zone and no validation set can stop the training"
    )


def rule_exclusion(
    dataset: Dataset,
    zones: tuple[int, int],
    model: str,
    fraction: float,
    outer_folds: int,
    points: np.ndarray | None = None,
    held_out: bool = False,
) -> str | None:
    """The rule that leaves out a model with a training fraction on a zone grid, or None."""
    name = f"{zones[0]}x{zones[1]}"
    points_per_zone = dataset.points_per_zone(zones, points)
    if fraction < 1.0 and points_per_zone <= 1:
        return (
            f"training fraction below 1 on the zone grid {name}: each zone is one point, so a smaller "
            "training set cannot keep whole points and every zone"
        )
    if model in CNN_MODELS and points_per_zone <= 1:
        if held_out:
            return (
                f"cnn on the zone grid {name}: each training zone has one point, "
                "so a point-grouped validation set cannot contain known zones"
            )
        return cnn_exclusion(zones)
    if model in CNN_MODELS and fraction < 1.0:
        point_count = len(dataset.labels) if points is None else len(points)
        outer_training_points = point_count * (outer_folds - 1) / outer_folds
        if round(fraction * outer_training_points) <= zones[0] * zones[1]:
            return (
                f"cnn with training fraction {fraction:g} on the zone grid {name}: the training part holds one "
                "point per zone, so it cannot give a validation set of known zones inside the inner loop"
            )
    return None


def build_grid(
    dataset: Dataset,
    zones: list[tuple[int, int]],
    models: list[str],
    quick: bool = False,
    sensors: tuple[str, ...] = SENSORS,
    time_options: tuple[bool, ...] = (False, True),
    train_fractions: tuple[float, ...] = (1.0,),
    outer_folds: int = 5,
    *,
    test_session: str | None = None,
    test_condition: str | None = None,
    board_subsets: tuple[tuple[str, ...], ...] | None = None,
    time_difference_normalisation: str = "none",
) -> Grid:
    """Every configuration that was requested and that the data allows, and why the others are left out.

    The default uses every non-empty subset of the boards (in `--quick`, the first board, the
    first two and all). `board_subsets`, `sensors` and `time_options` select what to request. A requested
    configuration that the data cannot support is left out and listed in `Grid.missing`: call
    `Grid.check_complete` to make this an error. Time differences need two boards or more and the
    onset times of every board of the subset. A rule leaves out the CNN on a zone grid with one
    point per zone (`Grid.excluded`).

    Each of `train_fractions` gives its own configuration. A training fraction below 1 is left out on a
    zone grid with one point per zone, and the CNN is left out where the fraction leaves one point per
    zone in the training part of `outer_folds` folds.

    With `test_session` or `test_condition`, both sides need taps recorded by all selected
    boards. The CNN rule checks the training points only.
    """
    holdout = holdout_for(test_session, test_condition)
    if holdout is not None:
        dataset.check_extra_conditions(holdout)
        dataset.held_out_split(*holdout)
    subsets = [c for n in range(1, len(dataset.boards) + 1) for c in itertools.combinations(dataset.boards, n)]
    if board_subsets is not None:
        unknown = set(board_subsets) - set(subsets)
        if unknown:
            raise ValueError(f"unknown board subsets: {', '.join(sorted(''.join(subset) for subset in unknown))}")
        subsets = list(board_subsets)
    elif quick:
        subsets = [s for s in subsets if s in {dataset.boards[:1], dataset.boards[:2], dataset.boards}]
    grid = Grid([])
    no_imu = [b for b in dataset.boards if b not in dataset.imu]
    no_times = [b for b in dataset.boards if b not in dataset.times]
    for zone_grid, subset, sensor in itertools.product(zones, subsets, sensors):
        if quick and sensor == "imu":
            continue
        board_rows = dataset.rows_for(subset)
        uses_imu = sensor in ("imu", "both")
        rows = dataset.rows_for(subset, uses_imu)
        excluded = None
        split_without_imu = False
        points = dataset.subset_points(rows)
        if not len(board_rows):
            excluded = f"no taps have all boards {', '.join(subset)}"
        elif holdout is not None:
            kind, name = holdout
            train_boards, test_boards = dataset.held_out_split(kind, name, board_rows)
            if not len(train_boards) or not len(test_boards):
                side = f"the training {kind}s" if not len(train_boards) else f"test {kind} {name!r}"
                excluded = f"no taps in {side} have all boards {', '.join(subset)}"
            else:
                train, test = dataset.held_out_split(kind, name, rows)
                split_without_imu = uses_imu and (not len(train) or not len(test))
                points = np.unique(dataset.point[train])
        for with_time in time_options:
            if with_time and len(subset) < 2:
                continue  # a single board has no time difference: not a request
            if excluded:
                grid.excluded[excluded] = grid.excluded.get(excluded, 0) + len(models) * len(train_fractions)
                continue
            reasons = []
            if uses_imu and (not len(rows) or split_without_imu):
                detail = f" missing for board(s) {', '.join(no_imu)}" if no_imu else " missing from the required taps"
                reasons.append(f"IMU windows (imu_<board>){detail}")
            if with_time and not dataset.has_times(subset, rows):
                detail = (
                    f" missing for board(s) {', '.join(no_times)}" if no_times else " missing from the required taps"
                )
                reasons.append(f"onset times (t_<board>){detail}")
            for model, fraction in itertools.product(models, train_fractions):
                if reasons:
                    for reason in reasons:
                        grid.missing[reason] = grid.missing.get(reason, 0) + 1
                    continue
                reason = rule_exclusion(dataset, zone_grid, model, fraction, outer_folds, points, holdout is not None)
                if reason:
                    grid.excluded[reason] = grid.excluded.get(reason, 0) + 1
                else:
                    normalisation = time_difference_normalisation if with_time else "none"
                    grid.configurations.append(
                        Configuration(subset, sensor, with_time, zone_grid, model, fraction, normalisation)
                    )
    return grid


def outer_fold_count(dataset: Dataset, zones: tuple[int, int], plan: Plan, rows: np.ndarray | None = None) -> int:
    """Number of outer folds for a zone grid: `plan.outer_folds`, or fewer when the data cannot fill them.

    A fold needs a tap of each zone and a group. With 2 taps per point, the 16 x 8 grid
    allows 2 outer folds.
    """
    zone_of_point = dataset.zone_of_point(zones)
    rows = np.flatnonzero(dataset.primary) if rows is None else rows
    points = dataset.point[rows]
    taps_per_zone = np.bincount(zone_of_point[points]).max(initial=0)
    by_tap = dataset.points_per_zone(zones, dataset.subset_points(rows)) <= 1
    groups = len(rows) if by_tap else len(np.unique(points))
    folds = min(plan.outer_folds, int(taps_per_zone), groups)
    if folds < 2:
        raise ValueError(f"the zone grid {zones[0]}x{zones[1]} has too few taps for cross-validation")
    return folds


def build_units(configurations: list[Configuration], plan: Plan, dataset: Dataset) -> list[Unit]:
    """Every configuration and seed, for each outer fold, held-out session or held-out condition."""
    holdout = holdout_for(plan.test_session, plan.test_condition)
    if holdout is not None:
        dataset.check_extra_conditions(holdout)
        dataset.held_out_split(*holdout)
        return [
            Unit(c, seed, None, plan.test_session, plan.test_condition)
            for c in configurations
            if all(len(side) for side in dataset.held_out_split(*holdout, dataset.rows_for(c.boards, c.uses_imu)))
            for seed in plan.seeds
        ]
    combinations = {(c.zones, c.boards, c.uses_imu) for c in configurations}
    folds = {
        (zones, boards, uses_imu): outer_fold_count(dataset, zones, plan, dataset.rows_for(boards, uses_imu))
        for zones, boards, uses_imu in sorted(combinations)
    }
    return [
        Unit(c, seed, fold)
        for c in configurations
        for seed in plan.seeds
        for fold in range(folds[c.zones, c.boards, c.uses_imu])
    ]


def fit_scale(configuration: Configuration) -> float:
    """Relative cost of one fit: the inputs grow with the boards, and the IMU adds to the microphone."""
    sensors = (1.0 if configuration.uses_microphone else 0.0) + (0.5 if configuration.uses_imu else 0.0)
    return len(configuration.boards) * sensors


def estimate_seconds(unit: Unit, plan: Plan) -> float:
    """Estimated seconds of one unit on one thread: the fits of the inner loop and the final fit."""
    configuration = unit.configuration
    fixed, per_scale = SECONDS_PER_FIT[configuration.model]
    if configuration.model in CNN_MODELS:
        if plan.cnn_backend == "keras":
            fixed, per_scale = KERAS_SECONDS_PER_FIT[configuration.model]
            per_scale *= plan.cnn_epochs / CNN_EPOCHS
        else:
            per_scale *= min(plan.cnn_epochs, TORCH_ESTIMATE_EPOCHS) / TORCH_ESTIMATE_EPOCHS
    fits = len(parameter_combinations(configuration.model, plan)) * plan.inner_folds + 1
    zone_cost = ZONE_COST.get(configuration.zones, 1.0)
    if configuration.model in CNN_MODELS and zone_cost > 1.0:
        zone_cost = 1.0  # the CNN cost does not grow with the number of zones
    fraction_cost = 1.0
    if configuration.model in CNN_MODELS:
        fraction_cost = CNN_FRACTION_COST[0] + CNN_FRACTION_COST[1] * configuration.train_fraction
    return (fixed + per_scale * fit_scale(configuration)) * fits * zone_cost * fraction_cost


def order_units(units: list[Unit], plan: Plan) -> list[Unit]:
    """Longest units first, ties by key: a fixed order for any input order."""
    return sorted(units, key=lambda u: (-round(estimate_seconds(u, plan), 3), u.key))


def shard_units(units: list[Unit], plan: Plan, shard: int, shards: int) -> list[Unit]:
    """The units of one shard. The shards partition the list: each unit is in exactly one shard.

    The units are sorted by cost, then dealt one by one, so that each shard gets the same mix
    of cheap and expensive units.
    """
    if not 0 <= shard < shards:
        raise ValueError(f"shard {shard} is not in 0..{shards - 1}")
    return order_units(units, plan)[shard::shards]


# --------------------------------------------------------------------------- data


def load_raw(source: str) -> tuple[dict, list[str]]:
    """Raw dataset and tap-point labels for `source`: "synthetic" or the root of the recordings.

    This is the only function that reads recordings. It returns the keys that the sweep uses:
    `audio_<board>` (taps, samples), `imu_<board>` (taps, samples, 6), `t_<board>` (taps,) onset
    times in milliseconds on the shared clock, and `y`, the index of the tap point of each tap in
    the label list (`p<column>_<row>`). The keys `imu_<board>` and `t_<board>` are optional.
    A configuration that needs a missing key is reported by `build_grid`.

    Each session loads with its own boards. `group` holds the session of each tap.
    `take_label` and `take_stamp` identify the take within its session. `condition` has the
    recorded condition or `unknown`. `confidence` has the label grade or `ungraded`.
    `tap_pair` identifies pairs within each take. The value -1 marks an unpaired tap.
    In a combined dataset, `available_audio_<board>` and `available_imu_<board>` mark
    which taps have windows when that board or sensor is missing from some sessions.
    Each configuration uses only taps with windows from every selected board and sensor.
    The loader also returns the onset times
    from the sync frames or, without them, from the host arrival times (NaN, with time_source
    `unavailable`, when the boards of a take share no usable clock). By default it drops the taps
    without a valid IMU window. A continuous take is labelled through its labels
    file. Change only this function when the loader changes.

    The windows of the recordings have a margin of `AUGMENT_AUDIO_SHIFT_SAMPLES` and
    `AUGMENT_IMU_SHIFT_SAMPLES` samples on each side, for the onset shift of the augmented models. All the
    other learners use the centred window, which is the window without the margin.
    """
    if source == "synthetic":
        return synthetic_raw()
    from . import dataset as dataset_module

    root = Path(source)
    margins = {"audio_margin": AUGMENT_AUDIO_SHIFT_SAMPLES, "imu_margin": AUGMENT_IMU_SHIFT_SAMPLES}
    sessions = sorted(
        {
            path.parent.name
            for path in root.glob("*/*.npz")
            if not dataset_module.parse_name(path)[1].startswith("noise")
        }
    )
    if len(sessions) <= 1:
        return keep_tap_points(*dataset_module.load_recordings(root, **margins))

    recordings = []
    for session in sessions:
        try:
            recordings.append(dataset_module.load_recordings(root, session=session, **margins))
        except FileNotFoundError as error:
            print(f"skip {session}: {error}")
    if not recordings:
        raise FileNotFoundError(f"no usable recording session under {root.resolve()}")
    return keep_tap_points(*combine_recordings(recordings))


def combine_recordings(recordings: list[tuple[dict, list[str]]]) -> tuple[dict, list[str]]:
    """Combine the rows and remap the point labels of recordings with different boards."""
    labels = sorted({label for _, session_labels in recordings for label in session_labels})
    raw = {
        "y": np.concatenate(
            [np.searchsorted(labels, session_labels)[session["y"]] for session, session_labels in recordings]
        )
    }
    sessions = [session for session, _ in recordings]
    sizes = [len(session["y"]) for session in sessions]
    keys = sorted({key for session in sessions for key in session} - {"y"})
    for key in keys:
        example = next(session[key] for session in sessions if key in session)
        fill = {
            "condition": "unknown",
            "confidence": "ungraded",
            "take_label": "",
            "take_stamp": "",
            "tap_pair": -1,
        }.get(key, np.nan if key.startswith(("t_", "ws_", "onset_")) else 0)
        dtype = None if isinstance(fill, str) else example.dtype
        raw[key] = np.concatenate(
            [
                session[key] if key in session else np.full((size, *example.shape[1:]), fill, dtype=dtype)
                for session, size in zip(sessions, sizes)
            ]
        )
        if key.startswith(("audio_", "imu_")) and any(key not in session for session in sessions):
            raw[f"available_{key}"] = np.repeat([key in session for session in sessions], sizes)
    return raw, labels


TAP_POINT = re.compile(r"p\d+_\d+")


def keep_tap_points(raw: dict, labels: list[str]) -> tuple[dict, list[str]]:
    """Keep only the taps whose label is a tap point `p<column>_<row>`.

    A recording folder can also hold takes with other labels, for example a test take
    (`pilot_corners`) or noise takes. The sweep classifies tap points only, so it drops them.
    Every array whose first axis has one entry per tap is filtered along that axis; the loader
    returns no other array of that length.
    """
    y = np.asarray(raw["y"])
    kept_labels = [label for label in labels if TAP_POINT.fullmatch(label)]
    if not kept_labels:
        raise ValueError(
            f"no tap-point labels (p<column>_<row>) in the data, only: {', '.join(labels)}. A continuous take "
            "needs its labels file (<label>_labels.csv) with tap-point labels."
        )
    if len(kept_labels) == len(labels):
        if len(y) == 0:
            raise ValueError("no taps with a tap-point label are left after the loader filters")
        return raw, labels
    new_index = {labels.index(label): i for i, label in enumerate(kept_labels)}
    keep = np.isin(y, list(new_index))
    out = {}
    for key, value in raw.items():
        array = np.asarray(value) if not np.isscalar(value) else value
        out[key] = array[keep] if isinstance(array, np.ndarray) and array.ndim >= 1 and len(array) == len(y) else value
    out["y"] = np.asarray([new_index[int(v)] for v in y[keep]], dtype=y.dtype)
    if len(out["y"]) == 0:
        raise ValueError("no taps with a tap-point label are left after the loader filters")
    return out, kept_labels


def synthetic_raw(seed: int = 0, taps_per_point: int = 2) -> tuple[dict, list[str]]:
    """A stand-in with the shape of the first session: 16 x 8 points, 3 boards, microphone, IMU, onset times.

    The values are not a result. The onset times follow the distance from the tap to each board
    at 400 m/s, with a jitter of 0.4 ms, rounded to the 2 ms blocks of the onset detector.
    """
    table = (1.6, 0.8)
    boards = {"A": (0.05, 0.4), "B": (1.55, 0.4), "C": (0.8, 0.05)}
    from . import dataset as dataset_module

    raw, _ = dataset_module.synthetic(
        n_per_zone=taps_per_point, grid=POINT_GRID, table=table, boards=boards, sessions=1, seed=seed
    )
    columns, rows = POINT_GRID
    names = [f"p{k % columns:02d}_{k // columns:02d}" for k in range(columns * rows)]
    labels = sorted(names)
    zone = raw["y"]
    raw["y"] = np.array([labels.index(names[k]) for k in zone])
    generator = np.random.default_rng(seed + 1)
    x = (zone % columns + 0.5) * table[0] / columns
    y = (zone // columns + 0.5) * table[1] / rows
    start = generator.uniform(0.0, 1000.0, len(zone))
    for name, (bx, by) in boards.items():
        delay = np.hypot(x - bx, y - by) / 400.0 * 1000.0 + generator.normal(0.0, 0.4, len(zone))
        raw[f"t_{name}"] = np.round((start + delay) / 2.0) * 2.0
    del raw["group"]
    return raw, labels


def zone_of_label(label: str, points: tuple[int, int], zones: tuple[int, int]) -> int:
    """Zone index of a tap point label `p<column>_<row>` in a coarser grid, numbered row by row.

    A test compares this rule with `touchwood.dataset.point_zone`.
    """
    (point_columns, point_rows), (zone_columns, zone_rows) = points, zones
    if point_columns % zone_columns or point_rows % zone_rows:
        raise ValueError(
            f"a {point_columns}x{point_rows} point grid cannot be split into {zone_columns}x{zone_rows} zones"
        )
    column, row = (int(n) for n in label[1:].split("_"))
    return (row // (point_rows // zone_rows)) * zone_columns + column // (point_columns // zone_columns)


def border_distance_cm(label: str, zones: tuple[int, int]) -> float:
    """Distance in cm from a tap point to the nearest internal border of the zone grid (infinite without one).

    The point `p<column>_<row>` is the centre of its square of the point grid (host/DATASET.md).
    Each internal border crosses the whole table.
    """
    position = [
        (int(index) + 0.5) * size / count for index, size, count in zip(label[1:].split("_"), TABLE_CM, POINT_GRID)
    ]
    return min(
        (
            abs(coordinate - border * size / count)
            for coordinate, size, count in zip(position, TABLE_CM, zones)
            for border in range(1, count)
        ),
        default=float("inf"),
    )


def outside_band(dataset: Dataset, rows: np.ndarray, zones: tuple[int, int], band: float) -> np.ndarray:
    """The rows whose tap point is more than `band` cm from every internal zone border."""
    distances = np.array([border_distance_cm(label, zones) for label in dataset.labels])
    return rows[distances[dataset.point[rows]] > band]


def fit_length(windows: np.ndarray, length: int) -> np.ndarray:
    """Crop or zero-pad windows (taps, samples, ...) to `length` samples."""
    if windows.shape[1] >= length:
        return windows[:, :length]
    pad = [(0, 0), (0, length - windows.shape[1])] + [(0, 0)] * (windows.ndim - 2)
    return np.pad(windows, pad)


def _center_window(windows: np.ndarray, length: int) -> np.ndarray:
    windows = np.asarray(windows)
    if windows.shape[1] <= length:
        return fit_length(windows, length)
    start = (windows.shape[1] - length) // 2
    return windows[:, start : start + length]


def shrunk_covariance(windows: np.ndarray) -> np.ndarray:
    """Covariance of each window (taps, samples, channels), mean removed, shrunk towards its diagonal."""
    centred = windows - windows.mean(axis=1, keepdims=True)
    covariance = np.einsum("nti,ntj->nij", centred, centred, optimize=True) / centred.shape[1]
    identity = np.eye(covariance.shape[-1])
    return (1.0 - RIEMANN_SHRINKAGE) * covariance + (RIEMANN_SHRINKAGE * covariance + RIEMANN_FLOOR) * identity


def tap_numbers(raw: dict) -> np.ndarray:
    """Position of each tap within its take (session, take label and take stamp), counted from 0.

    The count runs over the taps that the loader returned, before the condition and confidence filters.
    So the number of a tap does not change with the filters of a sweep.
    """
    count: dict[tuple, int] = defaultdict(int)
    numbers = np.zeros(len(raw["y"]), dtype=int)
    take = zip(*(np.asarray(raw.get(key, [""] * len(raw["y"]))) for key in ("group", "take_label", "take_stamp")))
    for row, key in enumerate(take):
        numbers[row] = count[key]
        count[key] += 1
    return numbers


class Dataset:
    """The recordings of all taps, with the handcrafted features computed once.

    `raw` and `labels` come from `load_raw`. The features use no label, so computing them
    before the cross-validation leaks nothing. `self.raw` is always a new dictionary: a copy of `raw` with the
    key `tap_number` added (see `tap_numbers`), cut to the selected taps. The dictionary that the caller passes
    does not change.
    """

    def __init__(
        self,
        raw: dict,
        labels: list[str],
        source: str = "unknown",
        *,
        conditions: tuple[str, ...] | None = None,
        condition_aliases: dict[str, str] | None = None,
        min_confidence: str = "low",
        train_extra_conditions: tuple[str, ...] = (),
    ):
        if min_confidence not in CONFIDENCE_LEVELS:
            raise ValueError(f"min_confidence must be one of {', '.join(CONFIDENCE_LEVELS)}")
        aliases = dict(condition_aliases or {})
        self.tap_selection = tap_selection_options(
            {
                "conditions": conditions,
                "condition_aliases": aliases,
                "min_confidence": min_confidence,
                "train_extra_conditions": train_extra_conditions,
            }
        )
        recorded = raw.get("condition", np.full(len(raw["y"]), "unknown"))
        unknown_sources = sorted(aliases.keys() - set(recorded))
        if unknown_sources:
            raise ValueError(
                f"unknown condition alias sources: {', '.join(unknown_sources)}. "
                f"Recorded conditions: {', '.join(sorted(set(recorded)))}"
            )
        effective = np.asarray([aliases.get(name, name) for name in recorded], dtype=str)
        available = set(effective)
        for requested, description in ((conditions, "selected"), (train_extra_conditions, "extra training")):
            unknown_conditions = sorted(set(requested or ()) - available)
            if unknown_conditions:
                raise ValueError(
                    f"unknown {description} conditions: {', '.join(unknown_conditions)}. "
                    f"Available conditions after aliases: {', '.join(sorted(available))}"
                )
        raw = {**raw, "tap_number": tap_numbers(raw)}
        selected = effective != "none" if conditions is None else np.isin(effective, conditions)
        extra = np.isin(effective, train_extra_conditions)
        if (selected & extra).any():
            raise ValueError("use --conditions to select conditions distinct from --train-extra-conditions")
        if "confidence" in raw:
            confidence = confidence_mask(raw["confidence"], min_confidence)
            selected &= confidence
            extra &= confidence
        if not selected.any():
            raise ValueError("no taps match the condition and confidence filters")
        self._filtered = not selected.all()
        kept = selected | extra
        if not kept.all():
            raw = {key: value[kept] for key, value in raw.items()}
        self.primary = selected[kept]
        self.raw = raw
        self.labels = labels
        self.source = source
        self.taps = len(raw["y"])
        self.point = np.asarray(raw["y"])
        self.sessions = np.asarray(raw.get("group", []), dtype=str)
        self.conditions = effective[kept]
        self.pairs = self._find_pairs()
        self.boards = tuple(sorted(k[len("audio_") :] for k in raw if k.startswith("audio_")))
        if not self.boards:
            raise ValueError("the dataset has no microphone window (key audio_<board>)")
        self.audio = {b: audio_features(_center_window(raw[f"audio_{b}"], 800)) for b in self.boards}
        self.imu = {b: imu_features(_center_window(raw[f"imu_{b}"], 100)) for b in self.boards if f"imu_{b}" in raw}
        self.times = {b: np.asarray(raw[f"t_{b}"], dtype=float) for b in self.boards if f"t_{b}" in raw}
        self.times = {b: t for b, t in self.times.items() if np.isfinite(t).any()}
        self._zone_cache: dict[tuple[int, int], np.ndarray] = {}
        self._row_cache: dict[tuple[tuple[str, ...], bool], np.ndarray] = {}

    def rows_for(self, boards: tuple[str, ...], uses_imu: bool = False) -> np.ndarray:
        """Rows for splitting, with windows from every selected board and sensor."""
        eligible = self.eligible_rows(boards, uses_imu)
        return eligible if self.primary.all() else eligible[self.primary[eligible]]

    def eligible_rows(self, boards: tuple[str, ...], uses_imu: bool) -> np.ndarray:
        """All rows with the required windows, including eligible training extras."""
        key = (boards, uses_imu)
        if key not in self._row_cache:
            eligible = np.ones(self.taps, dtype=bool)
            for board in boards:
                eligible &= self.raw.get(f"available_audio_{board}", board in self.audio)
                if uses_imu:
                    eligible &= self.raw.get(f"available_imu_{board}", board in self.imu)
            self._row_cache[key] = np.flatnonzero(eligible)
        return self._row_cache[key]

    def check_extra_conditions(self, holdout: tuple[str, str]) -> None:
        if "train_extra_conditions" in self.tap_selection:
            raise ValueError(f"--train-extra-conditions and --test-{holdout[0]} cannot be used together")

    def has_times(self, boards: tuple[str, ...], rows: np.ndarray | None = None) -> bool:
        return all(b in self.times and (rows is None or np.isfinite(self.times[b][rows]).any()) for b in boards)

    def zone_of_point(self, zones: tuple[int, int]) -> np.ndarray:
        if zones not in self._zone_cache:
            self._zone_cache[zones] = np.array([zone_of_label(label, POINT_GRID, zones) for label in self.labels])
        return self._zone_cache[zones]

    def points_per_zone(self, zones: tuple[int, int], points: np.ndarray | None = None) -> int:
        """The largest number of tap points in one zone of the grid."""
        zone_of_point = self.zone_of_point(zones)
        return int(np.bincount(zone_of_point if points is None else zone_of_point[points]).max(initial=0))

    def subset_points(self, rows: np.ndarray) -> np.ndarray | None:
        """Points of a restricted set of rows. None keeps the original full-dataset rules."""
        return None if len(rows) == self.taps and not self._filtered else np.unique(self.point[rows])

    def _find_pairs(self) -> np.ndarray:
        """Find complete pairs after dataset filtering. Their indices are rows of the dataset."""
        members = defaultdict(list)
        if "tap_pair" in self.raw:
            keys = zip(self.sessions, self.raw["take_label"], self.raw["take_stamp"], self.raw["tap_pair"], self.point)
            for row, (session, label, stamp, pair, point) in enumerate(keys):
                if pair >= 0:
                    members[session, label, stamp, pair, point].append(row)
        return np.asarray([rows for rows in members.values() if len(rows) == 2], dtype=int).reshape(-1, 2)

    def session_names(self, rows: np.ndarray) -> list[str]:
        """Names of the recording sessions represented in the rows."""
        return np.unique(self.sessions[rows]).tolist() if self.sessions.shape == (self.taps,) else []

    def session_split(self, test_session: str, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Split eligible rows. With no row filter, also require both sessions to have taps."""
        return self.held_out_split("session", test_session, rows)

    def held_out_split(self, kind: str, name: str, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Split by session or effective condition. Validate both sides when no row filter is given."""
        values = self.sessions if kind == "session" else self.conditions
        if rows is not None:
            held_out = values[rows] == name
            return rows[~held_out], rows[held_out]
        if values.shape != (self.taps,):
            raise ValueError("cross-session evaluation needs a recording session for every tap")
        held_out = values == name
        if not held_out.any():
            available = ", ".join(np.unique(values))
            raise ValueError(f"no taps in test {kind} {name!r}. Available {kind}s: {available}")
        if held_out.all():
            raise ValueError(f"no training taps outside test {kind} {name!r}")
        return np.flatnonzero(~held_out), np.flatnonzero(held_out)

    def for_configuration(self, configuration: Configuration) -> ConfigurationData:
        return ConfigurationData(self, configuration)


def handcrafted_blocks(configuration: Configuration, audio: dict, imu: dict) -> list[np.ndarray]:
    """Feature blocks in board order, with microphone features before IMU features."""
    blocks = []
    for board in configuration.boards:
        if configuration.uses_microphone:
            blocks.append(audio[board])
        if configuration.uses_imu:
            blocks.append(imu[board])
    return blocks


class ConfigurationData:
    """The inputs of one configuration: labels, groups and the matrix of handcrafted features."""

    def __init__(self, dataset: Dataset, configuration: Configuration):
        self.dataset = dataset
        self.configuration = configuration
        zone_of_point = dataset.zone_of_point(configuration.zones)
        self.n_zones = configuration.zones[0] * configuration.zones[1]
        self.y = zone_of_point[dataset.point]
        self.rows = dataset.rows_for(configuration.boards, configuration.uses_imu)
        points_per_zone = dataset.points_per_zone(configuration.zones, dataset.subset_points(self.rows))
        self.grouping = "tap" if points_per_zone <= 1 else "point"
        self.groups = np.arange(dataset.taps) if self.grouping == "tap" else dataset.point
        blocks = handcrafted_blocks(configuration, dataset.audio, dataset.imu)
        self.time = None  # The time columns of the models.
        self.differences = None  # The time differences in ms, before the per-tap normalisation.
        if configuration.time_differences:
            self.differences = time_differences(dataset.times, configuration.boards)
            self.time = time_inputs(self.differences, configuration.time_difference_normalisation)
            blocks.append(self.time)
        self.matrix = np.hstack(blocks)
        # The blocks above without the time differences.
        self.handcrafted = self.matrix[:, : self.matrix.shape[1] - (0 if self.time is None else self.time.shape[1])]

    @cached_property
    def covariances(self) -> tuple[np.ndarray, tuple[int, ...]]:
        """The inputs of `riemann`: one row per tap, and the size of each covariance matrix in the row.

        Per board: the covariance of a time-delay embedding of the audio window
        (`RIEMANN_AUDIO_LAGS` lags), then the covariance of the 6 axes of the IMU window. No
        covariance crosses two boards or two sensors. The raw time differences follow the matrices.
        """
        blocks, sizes = [], []
        for b in self.configuration.boards:
            if self.configuration.uses_microphone:
                windows = np.asarray(_center_window(self.dataset.raw[f"audio_{b}"], 800), dtype=float)
                windows = windows - windows.mean(axis=1, keepdims=True)
                embedded = np.lib.stride_tricks.sliding_window_view(windows, RIEMANN_AUDIO_LAGS, axis=1)
                blocks.append(shrunk_covariance(embedded))
                sizes.append(RIEMANN_AUDIO_LAGS)
            if self.configuration.uses_imu:
                windows = np.asarray(_center_window(self.dataset.raw[f"imu_{b}"], 100), dtype=float)
                blocks.append(shrunk_covariance(windows))
                sizes.append(windows.shape[2])
        rows = [block.reshape(len(block), -1) for block in blocks]
        if self.time is not None:
            rows.append(self.time)
        return np.hstack(rows), tuple(sizes)

    @property
    def missing_time_fraction(self) -> float:
        return 0.0 if self.time is None else float(np.isnan(self.time[self.rows]).any(axis=1).mean())


# --------------------------------------------------------------------------- folds


def make_folds(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds (train indices, test indices) grouped by `groups` and stratified by `y` where possible."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a class with fewer taps than folds is expected
        return [(train_rows, test_rows) for train_rows, test_rows in cv.split(np.zeros(len(y)), y, groups)]


def inner_folds(
    y: np.ndarray, groups: np.ndarray, train: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds inside `train`, as indices of the full arrays. They never contain an index outside `train`.

    Fewer folds than `n_splits` if `train` holds fewer taps of each zone or fewer groups. No fold
    (an empty list) if even two folds are not possible.
    """
    n_splits = min(n_splits, int(np.bincount(y[train]).max()), len(np.unique(groups[train])))
    if n_splits < 2:
        return []
    folds = make_folds(y[train], groups[train], n_splits, seed)
    return [(train[train_rows], train[test_rows]) for train_rows, test_rows in folds]


# --------------------------------------------------------------------------- learners


def training_subset(data: ConfigurationData, train: np.ndarray, seed: int, fold: int, fraction: float) -> np.ndarray:
    """The taps of `train` that remain with the training fraction `fraction`.

    The subset holds whole tap points: about `fraction` of the points of `train`, and at least one
    point of each zone. Each zone gets its share of the points. The points that the rounding leaves
    go to the zones with the largest remainders, in random order on a tie. The subset depends on
    `train` (so on the data, the zone grid, the seed and the fold), `seed`, `fold` and `fraction`.
    Configurations with the same eligible taps use the same subset. With a fraction of 1, it is `train`.
    """
    if not 0 < fraction <= 1:
        raise ValueError("training fractions must be in (0, 1]")
    if fraction == 1.0:
        return train
    generator = np.random.default_rng(np.random.SeedSequence([seed, fold, round(fraction * 1_000_000)]))
    points = data.dataset.point[train]
    zones = np.unique(data.y[train])
    of_zone = [np.unique(points[data.y[train] == zone]) for zone in zones]
    share = fraction * np.array([len(p) for p in of_zone])
    counts = np.maximum(np.floor(share).astype(int), 1)
    left = max(round(share.sum()) - counts.sum(), 0)
    order = np.lexsort((generator.random(len(zones)), -(share - counts)))
    counts[order[:left]] += 1
    chosen = np.concatenate([generator.choice(p, size=n, replace=False) for p, n in zip(of_zone, counts)])
    return train[np.isin(points, chosen)]


def selection_groups(data: ConfigurationData, train: np.ndarray, fraction: float) -> tuple[np.ndarray, str]:
    """The groups of the inner folds, and their kind: "point" or "tap".

    The inner folds group by tap point, as the outer folds do. One case differs: a training fraction
    below 1 that leaves one point in every zone of `train`. A point group would then hide each inner
    test zone from the inner training set, and every combination of hyperparameters would score 0.
    The inner folds group by tap instead. The outer test fold stays grouped by point.
    """
    if fraction < 1.0 and len(np.unique(data.dataset.point[train])) == len(np.unique(data.y[train])):
        return np.arange(data.dataset.taps), "tap"
    return data.groups, data.grouping


def _symmetric_function(matrices: np.ndarray, function) -> np.ndarray:
    """`function` applied to the eigenvalues of symmetric matrices (..., n, n)."""
    values, vectors = np.linalg.eigh(matrices)
    return (vectors * function(values)[..., None, :]) @ np.swapaxes(vectors, -1, -2)


def _matrix_log(matrices: np.ndarray) -> np.ndarray:
    return _symmetric_function(matrices, lambda v: np.log(np.maximum(v, np.finfo(float).tiny)))


class TangentSpace(TransformerMixin, BaseEstimator):
    """Covariance matrices -> vectors in the tangent space at a reference matrix of the fit taps.

    A row of `X` holds square matrices of the sizes `block_sizes`, flattened, then `n_extra` other
    columns, which pass unchanged. For each matrix position, `fit` takes the log-Euclidean mean of
    the matrices of the rows of `fit` as the reference R. `transform` returns the upper triangle of
    log(R^-1/2 C R^-1/2), with the terms off the diagonal multiplied by the square root of 2, so
    that the Euclidean norm of the vector is the norm of the matrix.
    """

    def __init__(self, block_sizes: tuple[int, ...], n_extra: int = 0):
        self.block_sizes = block_sizes
        self.n_extra = n_extra

    def _blocks(self, X: np.ndarray) -> list[np.ndarray]:
        offsets = np.cumsum([0, *[size * size for size in self.block_sizes]])
        return [X[:, a:b].reshape(len(X), n, n) for a, b, n in zip(offsets, offsets[1:], self.block_sizes)]

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.references_ = [_symmetric_function(_matrix_log(c).mean(axis=0), np.exp) for c in self._blocks(X)]
        self.whiteners_ = [
            _symmetric_function(r, lambda v: 1.0 / np.sqrt(np.maximum(v, RIEMANN_FLOOR))) for r in self.references_
        ]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        outputs = []
        for covariance, whitener in zip(self._blocks(X), self.whiteners_):
            tangent = _matrix_log(whitener @ covariance @ whitener)
            rows, columns = np.triu_indices(covariance.shape[-1])
            outputs.append(tangent[:, rows, columns] * np.where(rows == columns, 1.0, np.sqrt(2.0)))
        if self.n_extra:
            outputs.append(X[:, -self.n_extra :])
        return np.hstack(outputs)


def sklearn_pipeline(model: str, parameters: dict, seed: int, block_sizes: tuple[int, ...] = (), n_time: int = 0):
    """Imputation of missing time differences, standardisation, then the classifier.

    `riemann` first maps its covariance matrices (`block_sizes`, then `n_time` time differences) to
    the tangent space. Every step is fitted on the training taps of each fit only.
    """
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if model == "knn":
        return make_pipeline(imputer, StandardScaler(), KNeighborsClassifier(**parameters))
    if model == "rf":
        return make_pipeline(
            imputer, RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed, **parameters)
        )
    if model == "logreg":
        return make_pipeline(imputer, StandardScaler(), LogisticRegression(max_iter=2000, **parameters))
    if model == "linsvm":
        return make_pipeline(
            imputer, StandardScaler(), LinearSVC(dual="auto", max_iter=20000, random_state=seed, **parameters)
        )
    if model == "riemann":
        return make_pipeline(
            TangentSpace(block_sizes, n_time),
            imputer,
            StandardScaler(),
            LogisticRegression(max_iter=2000, **parameters),
        )
    raise ValueError(f"unknown model {model!r}")


@dataclass(frozen=True)
class ScoredPrediction:
    labels: np.ndarray
    classes: np.ndarray
    scores: np.ndarray | None
    kind: str = "probability"  # or "decision_function": margins of the linear SVM


def sklearn_fit_predict(
    data: ConfigurationData,
    parameters: dict,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
    plan: Plan,
    *,
    return_scores: bool = False,
) -> np.ndarray | ScoredPrediction:
    model = data.configuration.model
    if model == "riemann":
        matrix, block_sizes = data.covariances
        n_time = 0 if data.time is None else data.time.shape[1]
        estimator = sklearn_pipeline(model, parameters, seed, block_sizes, n_time)
    else:
        matrix = data.matrix
        estimator = sklearn_pipeline(model, parameters, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence notices of the linear models
        estimator.fit(matrix[train], data.y[train])
    test_matrix = matrix[test]
    labels = estimator.predict(test_matrix)
    if not return_scores:
        return labels
    scores = None
    kind = "probability"
    if hasattr(estimator, "predict_proba"):
        scores = estimator.predict_proba(test_matrix)
    elif hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(test_matrix)
        if scores.ndim == 1:
            scores = np.column_stack((-scores, scores))
        kind = "decision_function"
    return ScoredPrediction(labels, estimator.classes_, scores, kind)


def limit_tensorflow_threads() -> None:
    """One thread for TensorFlow. This works only before its first use: the environment variables do the rest."""
    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass  # TensorFlow already runs: the limits came from the environment


def build_cnn(
    configuration: Configuration,
    n_time: int,
    n_classes: int,
    width: float,
    branch_dropout: float = 0.15,
    n_handcrafted: int = 0,
):
    """The small CNN of the project for any board subset, sensor choice and time differences.

    With `n_handcrafted` above 0, the handcrafted features go to the head as one more input.

    It reuses the encoders and the head of `touchwood.model`, which the notebook and the
    firmware export use. A branch is one board and one sensor. With two branches or more,
    each branch has branch dropout and an auxiliary classifier, as in `build_fusion_model`.
    The time differences go straight to the head, as extra features.
    """
    import keras
    from keras import layers

    from . import model as M

    audio_encoder = M.build_audio_encoder(width) if configuration.uses_microphone else None
    imu_encoder = M.build_imu_encoder(width) if configuration.uses_imu else None
    n_branches = len(configuration.boards) * (int(configuration.uses_microphone) + int(configuration.uses_imu))
    inputs, features, outputs = {}, [], {}

    def add_branch(embedding, name: str, seed: int):
        if n_branches > 1:
            embedding = M.BranchDropout(branch_dropout, seed=seed, name=f"drop_{name}")(embedding)
            outputs[f"aux_{name}"] = layers.Dense(n_classes, activation="softmax", name=f"aux_{name}")(embedding)
        features.append(embedding)

    for i, b in enumerate(configuration.boards):
        if audio_encoder is not None:
            inputs[f"audio_{b}"] = keras.Input((1, M.AUDIO_LEN, 1), name=f"audio_{b}")
            inputs[f"loge_{b}"] = keras.Input((1,), name=f"loge_{b}")
            embedding = layers.Concatenate(name=f"za_{b}")([audio_encoder(inputs[f"audio_{b}"]), inputs[f"loge_{b}"]])
            add_branch(embedding, f"audio_{b}", 10 * i)
        if imu_encoder is not None:
            inputs[f"imu_{b}"] = keras.Input((1, M.IMU_LEN, M.IMU_AXES), name=f"imu_{b}")
            add_branch(imu_encoder(inputs[f"imu_{b}"]), f"imu_{b}", 10 * i + 1)
    if n_time:
        inputs["time"] = keras.Input((n_time,), name="time")
        features.append(inputs["time"])
    if n_handcrafted:
        inputs["handcrafted"] = keras.Input((n_handcrafted,), name="handcrafted")
        features.append(inputs["handcrafted"])
    fused = layers.Concatenate(name="fused")(features) if len(features) > 1 else features[0]
    head = M.build_head(int(fused.shape[-1]), n_classes)
    return keras.Model(inputs, {"zone": head(fused), **outputs}, name="touchwood_sweep")


def cnn_imu_scale(data: ConfigurationData, train: np.ndarray) -> float:
    """One IMU scale for all boards, from the centred IMU windows of the training taps only."""
    if not data.configuration.uses_imu:
        return 1.0
    windows = [
        _center_window(np.asarray(data.dataset.raw[f"imu_{b}"]), IMU_LEN)[train] for b in data.configuration.boards
    ]
    return float(np.std(np.concatenate(windows))) or 1.0


def crop_windows(
    raw: dict, configuration: Configuration, rows: np.ndarray, shifts: dict[str, np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """Windows of `AUDIO_LEN` and `IMU_LEN` samples for the taps `rows`.

    The loader keeps a margin on each side of the nominal window. A shift of 0 gives the nominal
    (centred) window. `shifts` maps `audio_<board>` and `imu_<board>` to one shift per tap, in
    samples; a key without a shift gets the centred window. A shift is clamped to the margin.
    """
    lengths = {"audio": AUDIO_LEN, "imu": IMU_LEN}
    out = {}
    for b in configuration.boards:
        for sensor, used in (("audio", configuration.uses_microphone), ("imu", configuration.uses_imu)):
            if not used:
                continue
            key, length = f"{sensor}_{b}", lengths[sensor]
            windows = np.asarray(raw[key])[rows]
            if windows.shape[1] <= length:
                out[key] = fit_length(windows, length)
                continue
            centre = (windows.shape[1] - length) // 2
            shift = np.zeros(len(rows), dtype=int) if shifts is None or key not in shifts else shifts[key]
            starts = np.clip(centre + np.asarray(shift, dtype=int), 0, windows.shape[1] - length)
            out[key] = np.stack([windows[i, s : s + length] for i, s in enumerate(starts)])
    return out


def cnn_model_inputs(windows: dict, configuration: Configuration, imu_scale: float) -> dict[str, np.ndarray]:
    """Convert nominal-length windows to model inputs."""
    boards = configuration.boards
    if configuration.uses_microphone:
        return prepare(windows, boards, configuration.uses_imu, imu_scale)
    return {f"imu_{b}": (windows[f"imu_{b}"].astype(np.float32) / imu_scale)[:, None, :, :] for b in boards}


def scaled_time(
    data: ConfigurationData, train: np.ndarray, columns: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Time columns standardised with the training taps, and the standard deviation of each column.

    `columns` replaces the values to standardise (default `data.time`). The statistics always come from
    `data.time`. The standard deviation of a raw time difference is in ms.
    """
    if data.time is None:
        return None
    mean = np.nan_to_num(np.nanmean(data.time[train], axis=0))
    std = np.nan_to_num(np.nanstd(data.time[train], axis=0))
    std = np.where(std > 0, std, 1.0)
    columns = data.time if columns is None else columns
    return np.nan_to_num((columns - mean) / std).astype(np.float32), std


def scaled_handcrafted(data: ConfigurationData, train: np.ndarray, features: np.ndarray | None = None) -> np.ndarray:
    """Standardise features with the original training taps. A missing value gives 0."""
    if features is None:
        features = data.handcrafted
    with np.errstate(invalid="ignore", divide="ignore"):  # a column without a value in the training taps
        scaled = StandardScaler().fit(data.handcrafted[train]).transform(features)
    return np.nan_to_num(scaled).astype(np.float32)


def cnn_inputs(data: ConfigurationData, train: np.ndarray) -> dict[str, np.ndarray]:
    """Model inputs for every tap, from the centred windows. Scales come from the training taps only."""
    rows = np.arange(data.dataset.taps)
    windows = crop_windows(data.dataset.raw, data.configuration, rows)
    inputs = cnn_model_inputs(windows, data.configuration, cnn_imu_scale(data, train))
    time = scaled_time(data, train)
    if time is not None:
        inputs["time"] = time[0]
    if data.configuration.model in HYBRID_MODELS:
        inputs["handcrafted"] = scaled_handcrafted(data, train)
    return inputs


def augment_cnn_inputs(
    data: ConfigurationData, train: np.ndarray, rows: np.ndarray, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """One augmented batch of model inputs for the fit taps `rows`. Never call it on validation or test taps.

    1. Onset shift: each board and sensor gets its own random crop inside the loader margin
       (`AUGMENT_AUDIO_SHIFT_SAMPLES`, `AUGMENT_IMU_SHIFT_SAMPLES`). The crop happens on the raw
       windows, before the transform of `prepare`, so a shift of 0 gives exactly the input of `cnn`.
    2. Tap force: one gain per tap for all boards (`AUGMENT_FORCE_DB`), plus a small gain per board
       (`AUGMENT_BOARD_GAIN_DB`) for the coupling variation between taps. The audio is peak-normalised,
       so the gain moves `loge_<board>`. On the IMU, the gain scales the window minus its mean
       (gravity and offsets stay as they are).
    3. Noise: white noise at a random signal-to-noise ratio (`AUGMENT_NOISE_SNR_DB`), per axis on the IMU.
    4. Time differences: Gaussian jitter of `AUGMENT_TIME_JITTER_MS`, before the per-tap normalisation. It is
       independent of the onset shift by design. The shift models an error of the window position of up
       to 2 ms; carried into the time differences (standard deviation about 1 ms on the first session), it
       would hide them.

    The synthetic dataset has no margin, so it gets no onset shift.
    """
    configuration = data.configuration
    margins = {"audio": AUGMENT_AUDIO_SHIFT_SAMPLES, "imu": AUGMENT_IMU_SHIFT_SAMPLES}
    shifts = {
        f"{sensor}_{b}": rng.integers(-margin, margin + 1, len(rows))
        for b in configuration.boards
        for sensor, margin in margins.items()
    }
    windows = crop_windows(data.dataset.raw, configuration, rows, shifts)
    imu_scale = cnn_imu_scale(data, train)
    hybrid = configuration.model in HYBRID_MODELS
    if hybrid:
        # Both inputs must come from the same raw windows after gain and noise.
        batch = {
            key: value.astype(np.float64)[:, None, :, None]
            if key.startswith("audio_")
            else value.astype(np.float64)[:, None]
            for key, value in windows.items()
        }
    else:
        batch = cnn_model_inputs(windows, configuration, imu_scale)
    force_db = rng.uniform(-AUGMENT_FORCE_DB, AUGMENT_FORCE_DB, len(rows))
    for b in configuration.boards:
        gain_db = force_db + rng.uniform(-AUGMENT_BOARD_GAIN_DB, AUGMENT_BOARD_GAIN_DB, len(rows))
        gain = (10.0 ** (gain_db / 20.0))[:, None, None, None]
        if f"audio_{b}" in batch:
            audio = batch[f"audio_{b}"]
            signal = (audio - audio.mean(axis=2, keepdims=True)) * gain if hybrid else audio
            rms = np.sqrt(np.mean(signal**2, axis=(1, 2, 3), keepdims=True)) + 1e-6
            snr = 10.0 ** (rng.uniform(*AUGMENT_NOISE_SNR_DB, len(rows)) / 20.0)[:, None, None, None]
            noise = rng.normal(0.0, 1.0, audio.shape) * rms / snr
            if hybrid:
                batch[f"audio_{b}"] = audio * gain + noise
            else:
                batch[f"audio_{b}"] = (audio + noise).astype(np.float32)
                batch[f"loge_{b}"] = (batch[f"loge_{b}"] + (gain_db / 20.0 / LOGE_SCALE)[:, None]).astype(np.float32)
        if f"imu_{b}" in batch:
            imu = batch[f"imu_{b}"]
            mean = imu.mean(axis=2, keepdims=True)
            residual = (imu - mean) * gain
            rms = np.sqrt(np.mean(residual**2, axis=2, keepdims=True)) + 1e-6
            snr = 10.0 ** (rng.uniform(*AUGMENT_NOISE_SNR_DB, len(rows)) / 20.0)[:, None, None, None]
            noise = rng.normal(0.0, 1.0, imu.shape) * rms / snr
            if hybrid:
                batch[f"imu_{b}"] = imu + (imu - mean) * (gain - 1.0) + noise
            else:
                batch[f"imu_{b}"] = (mean + residual + noise).astype(np.float32)
    if hybrid:
        windows = {key: value[:, 0].reshape(windows[key].shape) for key, value in batch.items()}
        audio = {
            b: audio_features(windows[f"audio_{b}"]) for b in configuration.boards if configuration.uses_microphone
        }
        imu = {b: imu_features(windows[f"imu_{b}"]) for b in configuration.boards if configuration.uses_imu}
        batch = cnn_model_inputs(windows, configuration, imu_scale)
        batch["handcrafted"] = scaled_handcrafted(data, train, np.hstack(handcrafted_blocks(configuration, audio, imu)))
    time = scaled_time(data, train)
    if time is not None:
        scaled, std = time
        jitter = rng.normal(0.0, AUGMENT_TIME_JITTER_MS, (len(rows), data.differences.shape[1]))
        if configuration.time_difference_normalisation == "none":
            batch["time"] = (scaled[rows] + jitter / std).astype(np.float32)
        else:  # The jitter is in ms, so it goes on the differences before the normalisation.
            columns = time_inputs(data.differences[rows] + jitter, configuration.time_difference_normalisation)
            batch["time"] = scaled_time(data, train, columns)[0]
    return batch


def cnn_validation_split(data: ConfigurationData, train: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit taps and validation taps (early stop) of the CNN inside `train`, grouped by point."""
    held_out = inner_folds(data.y, data.groups, train, CNN_VALIDATION_FOLDS, seed)
    if not held_out:
        raise ValueError("the training set holds too few taps of each zone to hold out a validation set")
    fit_rows, validation_rows = held_out[0]
    # With a small training fraction, a zone can have all its points in the validation fold. The model
    # would then never learn that zone, so its validation taps go back to the fit taps. With the full
    # training set this never occurs on the first session.
    unseen = np.isin(data.y[validation_rows], data.y[fit_rows], invert=True)
    if unseen.any():
        fit_rows = np.sort(np.concatenate([fit_rows, validation_rows[unseen]]))
        validation_rows = validation_rows[~unseen]
        if len(validation_rows) == 0:
            raise ValueError("no validation tap is left after the taps of unseen zones went back to the fit taps")
    return fit_rows, validation_rows


def point_to_zone_scores(scores: np.ndarray, point_zones: np.ndarray, n_zones: int) -> np.ndarray:
    """Sum the score of each point into its zone, in zone order."""
    return scores @ (point_zones[:, None] == np.arange(n_zones)).astype(scores.dtype)


def cnn_fit_predict(
    data: ConfigurationData,
    parameters: dict,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
    plan: Plan,
    *,
    return_scores: bool = False,
    on_torch_fit: Callable[[TrainingResult, Inputs, np.ndarray, np.ndarray], None] | None = None,
) -> np.ndarray | ScoredPrediction:
    """Train the CNN on `train` and predict `test`.

    One fold of up to `CNN_VALIDATION_FOLDS` folds of `train` (about 17 percent when every zone has
    6 taps or more, a larger share with fewer taps; grouped by tap point and
    stratified by zone) stops the training early. Each zone needs several taps in `train` for
    this: if it has not, the function raises `ValueError` and the sweep leaves the CNN out of
    such zone grids (see `cnn_exclusion`).

    With PyTorch, `on_torch_fit` can inspect the restored fit and its input rows.
    """
    primary = data.dataset.primary[train]
    fit_rows, validation_rows = cnn_validation_split(data, train[primary], seed)
    if not primary.all():
        extra_rows = extra_training_rows(data, fit_rows, validation_rows, train[~primary])
        fit_rows = np.concatenate([fit_rows, extra_rows])
        train = np.concatenate([train[primary], extra_rows])
    inputs = cnn_inputs(data, train)
    configuration = data.configuration
    fit_targets = data.y[fit_rows]
    validation_zones = data.y[validation_rows]
    train_on_points = configuration.model in POINT_MODELS
    class_to_zone = np.arange(data.n_zones)
    if train_on_points:
        points, fit_targets = np.unique(data.dataset.point[fit_rows], return_inverse=True)
        class_to_zone = data.dataset.zone_of_point(configuration.zones)[points]
    augment = partial(augment_cnn_inputs, data, train) if configuration.model in AUGMENTED_MODELS else None

    arguments = (inputs, fit_rows, validation_rows, test, fit_targets, validation_zones, class_to_zone)
    if plan.cnn_backend == "torch":
        from .torch_cnn import cnn_fit_predict as torch_fit_predict

        scores = torch_fit_predict(
            *arguments,
            boards=configuration.boards,
            sensors=configuration.sensors,
            seed=seed,
            n_zones=data.n_zones,
            augment=augment,
            epochs=plan.cnn_epochs,
            reduce_on_zone_accuracy=train_on_points,
            on_fit=on_torch_fit,
            **parameters,
        )
    else:
        scores = keras_fit_scores(
            *arguments,
            configuration=configuration,
            seed=seed,
            n_zones=data.n_zones,
            augment=augment,
            epochs=plan.cnn_epochs,
            **parameters,
        )
    prediction = scores.argmax(axis=1)
    return ScoredPrediction(prediction, np.arange(data.n_zones), scores) if return_scores else prediction


def keras_fit_scores(
    inputs,
    fit_rows,
    validation_rows,
    test,
    fit_targets,
    validation_zones,
    class_to_zone,
    *,
    configuration,
    seed,
    learning_rate,
    width,
    epochs,
    n_zones,
    augment,
) -> np.ndarray:
    import keras

    limit_tensorflow_threads()
    keras.utils.set_random_seed(seed)
    n_time = inputs["time"].shape[1] if "time" in inputs else 0
    n_handcrafted = inputs["handcrafted"].shape[1] if "handcrafted" in inputs else 0
    train_on_points = configuration.model in POINT_MODELS
    model = build_cnn(configuration, n_time, len(class_to_zone), width, n_handcrafted=n_handcrafted)
    names = ["zone", *[layer.name for layer in model.layers if layer.name.startswith("aux_")]]
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss={n: "sparse_categorical_crossentropy" for n in names},
        loss_weights={"zone": 1.0, **{n: 0.3 for n in names if n != "zone"}},
        metrics=None if train_on_points else {"zone": ["accuracy"]},
        jit_compile=False,  # XLA compilation costs seconds per fit and the models are small
    )
    # With a single output, Keras names the metric "accuracy" instead of "zone_accuracy".
    monitor = "val_zone_accuracy" if len(names) > 1 else "val_accuracy"

    def pick(rows):
        return {k: v[rows] for k, v in inputs.items()}

    def targets(labels):
        return dict.fromkeys(names, labels)

    callbacks = []
    if train_on_points:

        class ValidationZoneAccuracy(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                samples = [
                    self.model(pick(validation_rows[start : start + 128]), training=False)["zone"]
                    for start in range(0, len(validation_rows), 128)
                ]
                scores = point_to_zone_scores(np.concatenate(samples), class_to_zone, n_zones)
                logs["val_zone_accuracy"] = float(accuracy_score(validation_zones, scores.argmax(axis=1)))

        callbacks.append(ValidationZoneAccuracy())
        monitor = rate_monitor = "val_zone_accuracy"
        rate_mode = "max"
        validation = None
    else:
        rate_monitor = "val_loss"
        rate_mode = "min"
        validation = pick(validation_rows), targets(validation_zones)

    class KerasAugmentedBatches(keras.utils.PyDataset):
        def __init__(self):
            super().__init__(workers=1, use_multiprocessing=False)
            self.order = np.arange(len(fit_rows))
            self.rng = np.random.default_rng(seed)
            self.on_epoch_end()

        def on_epoch_end(self):
            self.rng.shuffle(self.order)

        def __len__(self):
            return int(np.ceil(len(self.order) / CNN_BATCH_SIZE))

        def __getitem__(self, index):
            selected = self.order[index * CNN_BATCH_SIZE : (index + 1) * CNN_BATCH_SIZE]
            return augment(fit_rows[selected], self.rng), targets(fit_targets[selected])

    fit_source = KerasAugmentedBatches() if augment is not None else pick(fit_rows)
    fit_labels = None if augment is not None else targets(fit_targets)
    model.fit(
        fit_source,
        fit_labels,
        validation_data=validation,
        epochs=epochs,
        batch_size=CNN_BATCH_SIZE,
        verbose=0,
        callbacks=[
            *callbacks,
            keras.callbacks.EarlyStopping(monitor, patience=CNN_PATIENCE, restore_best_weights=True, mode="max"),
            keras.callbacks.ReduceLROnPlateau(
                rate_monitor, mode=rate_mode, factor=0.5, patience=max(CNN_PATIENCE // 2, 1)
            ),
        ],
    )
    scores = model.predict(pick(test), verbose=0, batch_size=128)["zone"]
    keras.backend.clear_session()
    return point_to_zone_scores(scores, class_to_zone, n_zones) if train_on_points else scores


# A learner is `fit_predict(data, parameters, train, test, seed, plan) -> predictions for the `test` taps`.
LEARNERS = {name: cnn_fit_predict if name in CNN_MODELS else sklearn_fit_predict for name in MODELS}


# --------------------------------------------------------------------------- nested cross-validation


def extra_training_rows(data: ConfigurationData, train: np.ndarray, test: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """Keep extra taps at training points that are absent from this split's held-out taps."""
    points = data.dataset.point
    allowed = np.setdiff1d(points[train], points[test])
    return extra[np.isin(points[extra], allowed)]


def select_parameters(
    data: ConfigurationData,
    train: np.ndarray,
    seed: int,
    plan: Plan,
    groups: np.ndarray | None = None,
    *,
    folds_allowed: bool = True,
    extra: np.ndarray | None = None,
    train_filter: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[dict, float | None, list[dict], int]:
    """Inner loop: the combination with the best mean accuracy on the inner folds.

    Sees `train` only. `groups` replaces the groups of the inner folds (see `selection_groups`).
    Add eligible taps from `extra` after the split of each inner fold.
    `train_filter` removes taps from the training part of each inner fold, and not from its test part.
    On a tie, the first combination in the grid wins. If `train` is too small
    for inner folds, or `folds_allowed` is false, the first combination is taken without a score.
    Returns (parameters, inner accuracy or None, one entry per combination, number of inner folds).
    """
    learner = LEARNERS[data.configuration.model]
    folds = (
        inner_folds(data.y, data.groups if groups is None else groups, train, plan.inner_folds, seed)
        if folds_allowed
        else []
    )
    if not folds:
        return parameter_combinations(data.configuration.model, plan)[0], None, [], 0
    if extra is not None and len(extra):
        folds = [(np.concatenate([fit, extra_training_rows(data, fit, test, extra)]), test) for fit, test in folds]
    if train_filter is not None:
        folds = [(train_filter(fit), test) for fit, test in folds]
    results = []
    for parameters in parameter_combinations(data.configuration.model, plan):
        scores = [
            accuracy_score(data.y[test_rows], learner(data, parameters, train_rows, test_rows, seed, plan))
            for train_rows, test_rows in folds
        ]
        results.append({"parameters": parameters, "accuracy": float(np.mean(scores))})
    best = max(range(len(results)), key=lambda i: (results[i]["accuracy"], -i))
    return results[best]["parameters"], results[best]["accuracy"], results, len(folds)


SCORE_DECIMALS = 4
# The result of a unit inside its saved fit. It marks a complete fit and holds the identity of each test tap.
SAVED_RESULT = "result.json"


def tap_scores(dataset: Dataset, data: ConfigurationData, test: np.ndarray, scored: ScoredPrediction) -> dict:
    """The class scores of the test taps, with the identity of each tap, as columns for the result file.

    `scores` has one column for each zone, in zone order, rounded to `SCORE_DECIMALS` decimals. A zone that the
    training part does not contain has the probability 0, or, for decision values, the row minimum minus 1.
    `score_kind` is `probability` or `decision_function` (the linear SVM gives margins, not probabilities).
    The files store the scores of every test tap, not only of the taps of a pair.
    A tap is identified by its session, take label, take stamp and number within the take, with its tap point.
    `tap_pair` is the pair number of the tap within its take, or -1 (see `Dataset._find_pairs`).
    """
    raw = dataset.raw
    kind = scored.kind
    zone_scores = np.zeros((len(test), data.n_zones))
    if kind == "decision_function":
        zone_scores[:] = (scored.scores.min(axis=1) - 1.0)[:, None]
    zone_scores[:, scored.classes] = scored.scores
    return {
        "score_kind": kind,
        "n_zones": data.n_zones,
        "session": dataset.sessions[test].tolist() if dataset.sessions.shape == (dataset.taps,) else [""] * len(test),
        "take_label": np.asarray(raw.get("take_label", np.full(dataset.taps, "")))[test].tolist(),
        "take_stamp": np.asarray(raw.get("take_stamp", np.full(dataset.taps, "")))[test].tolist(),
        "tap": raw["tap_number"][test].tolist(),
        "point": [dataset.labels[p] for p in dataset.point[test]],
        "tap_pair": np.asarray(raw.get("tap_pair", np.full(dataset.taps, -1)))[test].astype(int).tolist(),
        "zone": data.y[test].tolist(),
        "scores": np.round(zone_scores, SCORE_DECIMALS).tolist(),
    }


def evaluate_unit(dataset: Dataset, unit: Unit, plan: Plan) -> dict:
    """Choose hyperparameters on the training part, then score the test taps."""
    started = time.perf_counter()
    configuration = unit.configuration
    data = dataset.for_configuration(configuration)
    holdout = holdout_for(unit.test_session, unit.test_condition)
    holdout_fields = {}
    extra = None
    if holdout is None:
        # Configurations with the same eligible taps share the folds for one seed and grid.
        rows = data.rows
        outer_folds = outer_fold_count(dataset, configuration.zones, plan, rows)
        train_rows, test_rows = make_folds(data.y[rows], data.groups[rows], outer_folds, unit.seed)[unit.fold]
        train, test = rows[train_rows], rows[test_rows]
        train = training_subset(data, train, unit.seed, unit.fold, configuration.train_fraction)
        groups, inner_grouping = selection_groups(data, train, configuration.train_fraction)
        grouping = data.grouping
        folds_allowed = True
        if not dataset.primary.all():
            eligible = dataset.eligible_rows(configuration.boards, configuration.uses_imu)
            extra = extra_training_rows(data, train, test, eligible[~dataset.primary[eligible]])
    else:
        dataset.check_extra_conditions(holdout)
        kind, name = holdout
        train, test = dataset.held_out_split(kind, name, data.rows)
        if not len(train) or not len(test):
            raise ValueError(f"{unit.key} needs eligible taps on both sides of the {kind} split")
        outer_folds = 0
        groups, inner_grouping = dataset.point, "point"
        data.groups = groups  # The CNN validation split also uses point groups.
        grouping = kind
        folds_allowed = dataset.points_per_zone(configuration.zones, np.unique(groups[train])) > 1
        holdout_fields = {
            f"test_{kind}": name,
            "requested_seeds": len(plan.seeds),
        }
    train_filter = None
    if plan.train_exclude_band is not None:
        train_filter = partial(outside_band, dataset, zones=configuration.zones, band=plan.train_exclude_band)
    parameters, inner_accuracy, inner_results, inner_count = select_parameters(
        data,
        train,
        1000 * unit.seed + (unit.fold or 0),
        plan,
        groups,
        folds_allowed=folds_allowed,
        extra=extra,
        train_filter=train_filter,
    )
    if train_filter is not None:
        zones_before = np.unique(data.y[train])
        train = train_filter(train)
        if len(np.unique(data.y[train])) != len(zones_before):
            raise ValueError(f"{unit.key}: the training band removes every training tap of a zone")
        extra = None if extra is None else train_filter(extra)
    if extra is not None:
        train = np.concatenate([train, extra])
    truth = data.y[test]
    # Map dataset rows to prediction rows. A pair counts only if both rows are in this test set.
    test_index = np.full(dataset.taps, -1)
    test_index[test] = np.arange(len(test))
    pairs = test_index[dataset.pairs]
    pairs = pairs[(pairs >= 0).all(axis=1)]
    learner = LEARNERS[configuration.model]
    double_tap = {
        "n_double_tap_pairs": len(pairs),
        "double_tap_accuracy": None,
        "single_tap_accuracy_on_pairs": None,
        "double_tap_skip_reason": "no complete pairs in the test set",
    }
    scored = None
    fit_directory = None
    fit_options = {}
    if plan.save_fits is not None and configuration.model in CNN_MODELS:
        fit_directory = Path(plan.save_fits) / unit.key
        (fit_directory / SAVED_RESULT).unlink(missing_ok=True)  # The fit is incomplete until the result is back.
        fit_options["on_torch_fit"] = partial(save_fit, directory=fit_directory)
    if len(pairs) or plan.save_scores:
        scored = learner(data, parameters, train, test, unit.seed, plan, return_scores=True, **fit_options)
        prediction = scored.labels
    if len(pairs):
        if scored.scores is not None:
            combined = scored.classes[scored.scores[pairs].mean(axis=1).argmax(axis=1)]
            double_tap.update(
                double_tap_accuracy=float(accuracy_score(truth[pairs[:, 0]], combined)),
                single_tap_accuracy_on_pairs=float((prediction[pairs] == truth[pairs]).mean()),
                double_tap_skip_reason=None,
            )
        else:
            double_tap["double_tap_skip_reason"] = "model provides no class scores"
    elif scored is None:
        prediction = learner(data, parameters, train, test, unit.seed, plan)
    score_fields = {}
    if plan.save_scores:
        score_fields["test_scores"] = None if scored.scores is None else tap_scores(dataset, data, test, scored)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # zones absent from the test fold
        balanced = balanced_accuracy_score(truth, prediction)
    band_fields = {} if plan.train_exclude_band is None else {"train_exclude_band": plan.train_exclude_band}
    result = {
        "schema": RESULT_SCHEMA,
        "unit": unit.key,
        "configuration": {
            **asdict(configuration),
            "boards": list(configuration.boards),
            "zones": f"{configuration.zones[0]}x{configuration.zones[1]}",
        },
        "seed": unit.seed,
        "fold": unit.fold,
        "outer_folds": outer_folds,
        "inner_folds": inner_count,
        "quick": plan.quick,
        "cnn_grid": plan.cnn_grid,
        "cnn_backend": plan.cnn_backend,
        "grouping": grouping,
        "inner_grouping": inner_grouping,
        "n_zones": data.n_zones,
        "n_train": len(train),
        "train_fraction": configuration.train_fraction,
        "n_test": len(test),
        "train_sessions": dataset.session_names(train),
        "test_sessions": dataset.session_names(test),
        "train_conditions": np.unique(dataset.conditions[train]).tolist(),
        "test_conditions": np.unique(dataset.conditions[test]).tolist(),
        "unseen_test_taps": int((~np.isin(truth, data.y[train])).sum()),
        "missing_time_fraction": data.missing_time_fraction,
        "accuracy": float(accuracy_score(truth, prediction)),
        "balanced_accuracy": float(balanced),
        "confusion_matrix": confusion_matrix(truth, prediction, labels=range(data.n_zones)).tolist(),
        "chosen_parameters": parameters,
        "inner_accuracy": inner_accuracy,
        "inner_results": inner_results,
        "seconds": time.perf_counter() - started,
        "dataset": {"source": dataset.source, "taps": dataset.taps, **dataset.tap_selection},
        "host": platform.node(),
        **band_fields,
        **holdout_fields,
        **double_tap,
        **score_fields,
    }
    if fit_directory is not None:
        write_result(fit_directory / SAVED_RESULT, result)
    return result


def save_fit(result: TrainingResult, inputs: Inputs, fit_rows: np.ndarray, test_rows: np.ndarray, directory: Path):
    """Save the final fit of a unit for export. The export does not need the Keras operator reference."""
    from .torch_export import save_export_inputs

    save_export_inputs(result, inputs, fit_rows, test_rows, directory, reference_operators=False)


def write_result(path: Path, result: dict) -> None:
    """Write a JSON file atomically: a job killed in the middle never leaves a half-written result.

    The data goes to the disk before the rename, so that a crash of the node after the rename
    cannot leave an empty file under the final name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.part")
    with open(temporary, "w") as handle:
        handle.write(json.dumps(result))
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    try:
        directory = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return  # a file system that cannot open a directory: the rename is still atomic
    try:
        os.fsync(directory)
    except OSError:
        pass
    finally:
        os.close(directory)


def read_result(path: Path) -> dict | None:
    """The result in a file, or None if the file is missing, partial or corrupt (the unit is not done)."""
    try:
        result = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(result, dict) or "accuracy" not in result or "confusion_matrix" not in result:
        return None
    return result


def check_result_tap_selection(path: Path, result: dict, expected: dict) -> None:
    recorded = tap_selection_options(result.get("dataset", {}))
    if recorded != expected:
        raise TapSelectionMismatch(
            f"tap selection mismatch in {path}. Recorded {recorded}, requested {expected}. "
            "Use the same condition and confidence options or choose a new output folder."
        )


def is_cnn_result(result: dict) -> bool:
    configuration = result.get("configuration")
    return isinstance(configuration, dict) and configuration.get("model") in CNN_MODELS


def recorded_cnn_backend(result: dict) -> str | None:
    """Read the backend for a CNN result. Older files used Keras."""
    return result.get("cnn_backend", "keras") if is_cnn_result(result) else None


def recorded_cnn_grid(result: dict) -> dict | None:
    """Read the grid for a CNN result. Use the default grid for an older file."""
    if not is_cnn_result(result):
        return None
    if "cnn_grid" in result:
        return result["cnn_grid"]
    return Plan(quick=result.get("quick", False)).cnn_grid


def check_result_train_band(path: Path, result: dict, plan: Plan | None) -> None:
    if plan is None:
        return
    recorded, expected = result.get("train_exclude_band"), plan.train_exclude_band
    if recorded != expected:
        raise TrainBandMismatch(
            f"training band mismatch in {path}. Recorded {recorded}, requested {expected}. "
            "Use the same --train-exclude-band or choose a new output folder."
        )


def check_result_cnn_backend(path: Path, result: dict, plan: Plan | None) -> None:
    if not is_cnn_result(result):
        return
    recorded = recorded_cnn_backend(result)
    expected = plan.cnn_backend if plan is not None else DEFAULT_CNN_BACKEND
    if recorded != expected:
        raise CNNBackendMismatch(
            f"CNN backend mismatch in {path}. Recorded {recorded}, requested {expected}. "
            "Use the same --cnn-backend or choose a new output folder."
        )


def check_result_cnn_grid(path: Path, result: dict, plan: Plan | None) -> None:
    recorded = recorded_cnn_grid(result)
    if recorded is None:
        return
    expected = (plan if plan is not None else Plan(quick=result.get("quick", False))).cnn_grid
    if recorded != expected:
        raise CNNGridMismatch(
            f"CNN grid mismatch in {path}. Recorded {recorded}, requested {expected}. "
            "Use the same CNN grid options or choose a new output folder."
        )


# --------------------------------------------------------------------------- execution


@dataclass
class _Worker:
    dataset: Dataset | None = None
    plan: Plan | None = None
    output: Path | None = None


_WORKER = _Worker()


def _initialise_worker(dataset: Dataset, plan: Plan, output: Path) -> None:
    """Pool initialiser: keep the dataset, the plan and the output folder in the worker process."""
    _WORKER.dataset, _WORKER.plan, _WORKER.output = dataset, plan, output


def _work(unit: Unit) -> tuple[str, float, str | None]:
    """Run one unit in a worker. Returns (unit key, seconds, error text or None)."""
    started = time.perf_counter()
    try:
        path = unit.path(_WORKER.output)
        result = read_result(path)
        if result is None or not has_required_scores(result, _WORKER.plan):
            # Configure inter-operation threads before the worker first uses PyTorch.
            if (
                unit.configuration.model in CNN_MODELS
                and _WORKER.plan.cnn_backend == "torch"
                and "torch" not in sys.modules
            ):
                import torch

                torch.set_num_interop_threads(1)
            write_result(path, evaluate_unit(_WORKER.dataset, unit, _WORKER.plan))
        else:
            check_result_tap_selection(path, result, _WORKER.dataset.tap_selection)
            check_result_cnn_grid(path, result, _WORKER.plan)
            check_result_cnn_backend(path, result, _WORKER.plan)
            check_result_train_band(path, result, _WORKER.plan)
    except Exception as error:  # noqa: BLE001 - one failed unit must not stop the others
        return unit.key, time.perf_counter() - started, f"{type(error).__name__}: {error}"
    return unit.key, time.perf_counter() - started, None


@dataclass
class RunReport:
    done: int = 0
    skipped: int = 0
    failed: list[str] = field(default_factory=list)
    not_started: int = 0


def has_required_scores(result: dict, plan: Plan | None) -> bool:
    """False if the plan asks for an output that the unit of this result file does not have.

    These outputs are the test scores in the result file and, for a CNN unit, a complete saved fit.
    """
    if plan is None:
        return True
    fit_expected = plan.save_fits is not None and is_cnn_result(result)
    if fit_expected and not (Path(plan.save_fits) / result["unit"] / SAVED_RESULT).is_file():
        return False
    return not plan.save_scores or "test_scores" in result


def pending_units(
    units: list[Unit], output: Path, *, tap_selection: dict | None = None, plan: Plan | None = None
) -> tuple[list[Unit], int]:
    """The units without a valid result file, and the number of units with one.

    A file that is partial or corrupt does not count: its unit runs again.
    Every readable result in the output folder must use the requested tap selection.
    CNN results must also use the requested grid and backend. With `plan.save_scores`, a result without
    the test scores does not count: its unit runs again and replaces the file.
    """
    selection = tap_selection_options(tap_selection or {})
    completed = set()
    for path in Path(output).glob("*/*.json"):
        result = read_result(path)
        if result is not None:
            check_result_tap_selection(path, result, selection)
            check_result_cnn_grid(path, result, plan)
            check_result_cnn_backend(path, result, plan)
            check_result_train_band(path, result, plan)
            if has_required_scores(result, plan):
                completed.add(path)
    todo = [unit for unit in units if unit.path(output) not in completed]
    return todo, len(units) - len(todo)


def run(
    dataset: Dataset,
    units: list[Unit],
    plan: Plan,
    output: Path,
    workers: int = 1,
    stop_after: float | None = None,
    log_every: int = 25,
    log=print,
    started_at: float | None = None,
    units_per_worker: int | None = 1,
) -> RunReport:
    """Run the units that have no valid result file yet.

    Run the units without CNNs first and keep their workers for the full phase. Then run the CNN
    units in a separate phase. Keep the input order within each phase. Workers use one thread each.

    `started_at` is the start of the job, in seconds since the epoch (`time.time()`). It defaults
    to the call of `run`. Both phases share the `stop_after` deadline and the progress count.
    When the deadline passes, the run stops submitting units and finishes the ones it submitted.
    Run it again to continue.

    `units_per_worker` is the number of CNN units that a process runs before the pool replaces it
    (None: never). In the Keras backend, the process keeps about 850 MB after each CNN unit.
    Replacing the process frees this memory.
    """
    job_start = time.time() if started_at is None else started_at
    output = Path(output)
    todo, skipped = pending_units(units, output, tap_selection=dataset.tap_selection, plan=plan)
    cnn_units = [unit for unit in todo if unit.configuration.model in CNN_MODELS]
    if cnn_units and plan.cnn_backend == "torch" and find_spec("torch") is None:
        raise CNNBackendUnavailable(
            "PyTorch is required for --cnn-backend torch. Install it with `uv sync --extra cpu`, "
            "or select --cnn-backend keras."
        )
    report = RunReport(skipped=skipped)
    log(f"{len(units)} units in this run, {skipped} already done, {len(todo)} to run, {workers} worker(s)")
    started = time.monotonic()

    def finished(key: str, seconds: float, error: str | None) -> None:
        if error:
            report.failed.append(key)
            log(f"FAILED {key}: {error}")
            return
        report.done += 1
        if report.done % log_every == 0 or report.done == len(todo):
            elapsed = time.monotonic() - started
            remaining = elapsed / report.done * (len(todo) - report.done)
            log(
                f"[{report.done}/{len(todo)}] last {key} {seconds:.1f} s, elapsed {elapsed:.0f} s, left ~{remaining:.0f} s"
            )

    def out_of_time() -> bool:
        return stop_after is not None and time.time() - job_start >= stop_after

    def run_phase(phase: list[Unit], units_before_restart: int | None) -> None:
        if not phase or out_of_time():
            return
        if workers <= 1 and units_before_restart is None:
            _initialise_worker(dataset, plan, output)
            for unit in phase:
                if out_of_time():
                    return
                finished(*_work(unit))
            return

        # A fork after the parent starts OpenMP or TensorFlow threads can deadlock the workers.
        worker_count = min(max(workers, 1), len(phase))
        # Queue twice the workers, so a worker never waits for the parent. With a worker limit above
        # one unit, a queued task can stall while the pool replaces its worker: queue one per worker.
        pending_limit = (
            worker_count if units_before_restart is not None and units_before_restart > 1 else 2 * worker_count
        )
        queue = iter(phase)
        with ProcessPoolExecutor(
            worker_count,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialise_worker,
            initargs=(dataset, plan, output),
            max_tasks_per_child=units_before_restart,
        ) as pool:
            running = set()
            while True:
                while len(running) < pending_limit and not out_of_time():
                    unit = next(queue, None)
                    if unit is None:
                        break
                    running.add(pool.submit(_work, unit))
                if not running:
                    return
                complete, running = wait(running, return_when=FIRST_COMPLETED)
                for future in complete:
                    finished(*future.result())

    run_phase([unit for unit in todo if unit.configuration.model not in CNN_MODELS], None)
    run_phase(cnn_units, units_per_worker)
    report.not_started = len(todo) - report.done - len(report.failed)
    return report


def measured_unit_seconds(output: Path) -> dict[str, float]:
    """Mean seconds of a finished unit for each model, from the result files in `output` (empty if none)."""
    totals: dict[str, list[float]] = {}
    for path in Path(output).glob("*/*.json"):
        result = read_result(path)
        if result is not None:
            totals.setdefault(result["configuration"]["model"], []).append(float(result["seconds"]))
    return {model: float(np.mean(values)) for model, values in totals.items()}
