"""Transfer of the classical models between sessions and between groups of passes.

    uv run --extra cpu python scripts/session_transfer.py --data data/raw --quick --workers 8 \
        --output ~/.cache/touchwood-scratch/session-transfer/quick
    .venv/bin/python scripts/session_transfer.py --data data/raw --output ~/session-transfer --workers 192

The experiment trains `rf` and `logreg` of the sweep on one domain and tests them on another domain.
A domain is a recording session or a group of passes of session 2. Configuration: boards A, B and C,
microphone and IMU, handcrafted features and time differences, 4 x 2 zones, knuckle taps
(`finger=knuckle` for session 1). The directions:

- session 2 to session 1, and session 1 to session 2;
- inside session 2: passes 1-3 to passes 4-7 (`early_to_late`), and back (`late_to_early`). Board B
  was pressed again between pass 3 and pass 4. Pass 2 used a screwdriver handle and is not a knuckle
  take. The guided takes (`p*`) start after pass 3 and join passes 4-7, unless `--exclude-guided`.

The methods change the feature matrix (see `transform_matrix`), then optionally add labelled taps of
the target domain (few-shot calibration, see `draw_calibration`). The hyperparameters come from the
inner folds of the sweep (`select_parameters`) on the source domain only, grouped by tap point.
The domain statistics of the methods (medians, means and standard deviations) use every tap of the
domain without labels, also the test taps of the target domain. This is a transductive setting: an
installed device records unlabelled taps of the new session before the calibration. It is slightly
optimistic, because the statistics also use taps that come later than a real calibration.
The in-session reference is the cross-validation of the sweep, grouped by tap point, on the target
domain alone.

One task is one direction, method, model and draw, or one reference fold. Each task writes one JSON
file under `<output>/units/`. Run the same command again to continue after a stop. The report
(`report.md`, CSV tables and `few_shot.png`) is written at the end, or with `--report-only`.
"""

import os

# Set one thread per worker before NumPy and scikit-learn load.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import json
import multiprocessing
import re
import sys
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from touchwood import sweep as S
from touchwood.features import AUDIO_BANDS, AUDIO_FEATURES, IMU_AXES, IMU_FEATURES

HOST = Path(__file__).resolve().parents[1]
BOARDS = ("A", "B", "C")
ZONES = (4, 2)
MODELS = ("rf", "logreg")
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
SETTINGS = {
    "full": {"draws": 10, "shots": (1, 2, 4, 8), "weights": (1.0, 10.0), "reference_seeds": 3},
    "quick": {"draws": 2, "shots": (1, 4), "weights": (10.0,), "reference_seeds": 1},
}
PASS_LABEL = re.compile(r"sequence_pass(\d+)_.*")


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Layout:
    """Columns of the feature matrix: level columns of each board and time-difference columns."""

    level: tuple[int, ...]
    time: tuple[int, ...]
    width: int


def feature_layout(boards: tuple[str, ...] = BOARDS) -> Layout:
    """Column layout of `ConfigurationData.matrix` for both sensors and time differences.

    Each board has its microphone block (`AUDIO_FEATURES` columns), then its IMU block
    (`IMU_FEATURES` columns). The time differences follow the last board. The level columns are the
    log10 peak and log10 RMS of the microphone, and the log10 RMS and log10 peak of each accelerometer axis.
    """
    per_axis = IMU_FEATURES // IMU_AXES
    level, offset = [], 0
    for _ in boards:
        level += [offset + AUDIO_BANDS, offset + AUDIO_BANDS + 1]
        offset += AUDIO_FEATURES
        level += [offset + axis * per_axis + j for axis in ACCELEROMETER_AXES for j in (0, 1)]
        offset += IMU_FEATURES
    time_columns = tuple(range(offset, offset + len(boards) - 1))
    return Layout(tuple(level), time_columns, offset + len(boards) - 1)


@dataclass
class Experiment:
    """The eligible taps of the configuration, with the domains as row indices."""

    matrix: np.ndarray
    y: np.ndarray
    point: np.ndarray
    pairs: np.ndarray
    domains: dict[str, np.ndarray]
    layout: Layout
    notes: list[str] = field(default_factory=list)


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


def build_experiment(dataset: S.Dataset, include_guided: bool = True) -> Experiment:
    configuration = S.Configuration(BOARDS, "both", True, ZONES, "rf")
    data = dataset.for_configuration(configuration)
    rows = data.rows
    layout = feature_layout(BOARDS)
    if data.matrix.shape[1] != layout.width:
        raise ValueError(f"unexpected feature matrix width {data.matrix.shape[1]}, expected {layout.width}")
    index = np.full(dataset.taps, -1)
    index[rows] = np.arange(len(rows))
    pairs = index[dataset.pairs]
    pairs = pairs[(pairs >= 0).all(axis=1)]
    sessions = dataset.sessions[rows]
    early, late, note = pass_groups(
        sessions,
        dataset.raw["take_label"][rows],
        dataset.raw["take_stamp"][rows],
        SESSION_TWO,
        EARLY_PASSES,
        include_guided,
    )
    domains = {
        "session1": np.flatnonzero(sessions == SESSION_ONE),
        "session2": np.flatnonzero(sessions == SESSION_TWO),
        "session2_early": np.flatnonzero(early),
        "session2_late": np.flatnonzero(late),
    }
    for name, domain_rows in domains.items():
        if not len(domain_rows):
            raise ValueError(f"domain {name} has no eligible tap")
    return Experiment(data.matrix[rows], data.y[rows], dataset.point[rows], pairs, domains, layout, [note])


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
    - `time_offset`: each time difference minus its median in its domain (a constant clock offset per board);
    - `standardise`: every column standardised with the statistics of its domain;
    - `level`: each level column minus its median in its domain (a coupling gain per board and sensor);
    - `time_offset_level`: `time_offset`, then `level`.
    """
    if transform == "none":
        return matrix
    if transform == "without_time":
        return np.delete(matrix, layout.time, axis=1)
    if transform == "time_offset":
        return centre_per_domain(matrix, layout.time, domains)
    if transform == "standardise":
        return standardise_per_domain(matrix, domains)
    if transform == "level":
        return centre_per_domain(matrix, layout.level, domains)
    if transform == "time_offset_level":
        return centre_per_domain(centre_per_domain(matrix, layout.time, domains), layout.level, domains)
    raise ValueError(f"unknown transform {transform!r}")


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


def fit_scores(
    matrix: np.ndarray,
    y: np.ndarray,
    model: str,
    parameters: dict,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities of the test rows, and the classes. The pipeline is the one of the sweep."""
    estimator = S.sklearn_pipeline(model, parameters, seed)
    fit_options = {} if weights is None else {f"{estimator.steps[-1][0]}__sample_weight": weights}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence notices of the linear model
        estimator.fit(matrix[train], y[train], **fit_options)
    return estimator.predict_proba(matrix[test]), estimator.classes_


def scores_accuracy(
    scores: np.ndarray, classes: np.ndarray, rows: np.ndarray, y: np.ndarray, pairs: np.ndarray, subset=None
) -> dict:
    """Single-tap and double-tap accuracy of the scores of `rows`, optionally on a subset of these rows.

    A pair counts if both of its taps are in the scored rows. Its prediction is the class with the
    highest mean probability of its two taps.
    """
    rows = np.asarray(rows)
    if subset is not None:
        keep = np.isin(rows, subset)
        scores, rows = scores[keep], rows[keep]
    position = np.full(len(y), -1)
    position[rows] = np.arange(len(rows))
    local = position[pairs]
    local = local[(local >= 0).all(axis=1)]
    single = float((classes[scores.argmax(axis=1)] == y[rows]).mean()) if len(rows) else None
    double = None
    if len(local):
        double = float((classes[scores[local].mean(axis=1).argmax(axis=1)] == y[rows[local[:, 0]]]).mean())
    return {"single": single, "double": double, "n_test": len(rows), "n_pairs": len(local)}


def calibration_generator(direction: str, draw: int, shots: int) -> np.random.Generator:
    """The same calibration taps for every method and model of one direction, draw and shot count."""
    return np.random.default_rng(np.random.SeedSequence([list(DIRECTIONS).index(direction), draw, shots]))


def transfer_task(experiment: Experiment, task: dict, plan: S.Plan, shots: tuple, weights: tuple) -> dict:
    source_name, target_name = DIRECTIONS[task["direction"]]
    source, target = experiment.domains[source_name], experiment.domains[target_name]
    matrix = transform_matrix(experiment.matrix, task["transform"], experiment.layout, [source, target])
    model, draw = task["model"], task["draw"]
    view = feature_view(matrix, experiment.y, experiment.point, model)
    # The seed of the sweep for a held-out session: draws 0, 1 and 2 repeat the sweep seeds.
    parameters, inner_accuracy, _, inner_count = S.select_parameters(view, source, 1000 * draw, plan, experiment.point)
    scores, classes = fit_scores(matrix, experiment.y, model, parameters, source, target, draw)
    base = scores_accuracy(scores, classes, target, experiment.y, experiment.pairs)
    few_shot = []
    for count in shots:
        calibration, test = draw_calibration(
            target, experiment.y, experiment.point, count, calibration_generator(task["direction"], draw, count)
        )
        train = np.concatenate([source, calibration])
        same_test = scores_accuracy(scores, classes, target, experiment.y, experiment.pairs, subset=test)
        for weight in weights:
            sample_weight = np.concatenate([np.ones(len(source)), np.full(len(calibration), weight)])
            calibrated, calibrated_classes = fit_scores(
                matrix, experiment.y, model, parameters, train, test, draw, sample_weight
            )
            few_shot.append(
                {
                    "shots": count,
                    "weight": weight,
                    "n_calibration": len(calibration),
                    **scores_accuracy(calibrated, calibrated_classes, test, experiment.y, experiment.pairs),
                    "base_single": same_test["single"],
                    "base_double": same_test["double"],
                }
            )
    return {
        **task,
        "parameters": parameters,
        "inner_accuracy": inner_accuracy,
        "inner_folds": inner_count,
        "n_train": len(source),
        **base,
        "few_shot": few_shot,
    }


def reference_folds(y: np.ndarray, point: np.ndarray, rows: np.ndarray, outer_folds: int, seed: int) -> list:
    """Outer folds of the sweep on `rows` alone, grouped by tap point, as row indices."""
    folds = min(outer_folds, int(np.bincount(y[rows]).max()), len(np.unique(point[rows])))
    return [(rows[a], rows[b]) for a, b in S.make_folds(y[rows], point[rows], folds, seed)]


def reference_task(experiment: Experiment, task: dict, plan: S.Plan) -> dict:
    """One outer fold of the in-session cross-validation of the sweep on one domain."""
    rows = experiment.domains[task["domain"]]
    model, seed, fold = task["model"], task["seed"], task["fold"]
    train, test = reference_folds(experiment.y, experiment.point, rows, plan.outer_folds, seed)[fold]
    view = feature_view(experiment.matrix, experiment.y, experiment.point, model)
    parameters, inner_accuracy, _, _ = S.select_parameters(view, train, 1000 * seed + fold, plan, experiment.point)
    scores, classes = fit_scores(experiment.matrix, experiment.y, model, parameters, train, test, seed)
    return {
        **task,
        "parameters": parameters,
        "inner_accuracy": inner_accuracy,
        "n_train": len(train),
        **scores_accuracy(scores, classes, test, experiment.y, experiment.pairs),
    }


# --------------------------------------------------------------------------- tasks and workers


def task_key(task: dict) -> str:
    if task["kind"] == "transfer":
        return f"transfer/{task['direction']}/{task['transform']}/{task['model']}/draw{task['draw']}"
    return f"reference/{task['domain']}/{task['model']}/seed{task['seed']}-fold{task['fold']}"


def build_tasks(
    experiment: Experiment,
    plan: S.Plan,
    *,
    directions: tuple[str, ...],
    transforms: tuple[str, ...],
    models: tuple[str, ...],
    draws: int,
    reference_seeds: int,
) -> list[dict]:
    """Transfer tasks, then reference tasks. The random forest tasks come first: they are the longest."""
    tasks = [
        {"kind": "transfer", "direction": d, "transform": t, "model": m, "draw": draw}
        for m in models
        for d in directions
        for t in transforms
        for draw in range(draws)
    ]
    domains = sorted({DIRECTIONS[d][1] for d in directions})
    for domain in domains:
        rows = experiment.domains[domain]
        for seed in range(reference_seeds):
            count = len(reference_folds(experiment.y, experiment.point, rows, plan.outer_folds, seed))
            tasks += [
                {"kind": "reference", "domain": domain, "model": m, "seed": seed, "fold": f}
                for m in models
                for f in range(count)
            ]
    return sorted(tasks, key=lambda t: t["model"] != "rf")


@dataclass
class _Worker:
    experiment: Experiment | None = None
    plan: S.Plan | None = None
    shots: tuple = ()
    weights: tuple = ()
    output: Path | None = None


_WORKER = _Worker()


def _initialise(experiment: Experiment, plan: S.Plan, shots: tuple, weights: tuple, output: Path) -> None:
    _WORKER.experiment, _WORKER.plan, _WORKER.shots = experiment, plan, shots
    _WORKER.weights, _WORKER.output = weights, output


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
        if task["kind"] == "transfer":
            result = transfer_task(_WORKER.experiment, task, _WORKER.plan, _WORKER.shots, _WORKER.weights)
        else:
            result = reference_task(_WORKER.experiment, task, _WORKER.plan)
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
    return [r for path in sorted((Path(output) / "units").glob("**/*.json")) if (r := read_unit(path)) is not None]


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
    """The unit results as three pandas data frames: transfer, few-shot and reference."""
    import pandas as pd

    transfer = pd.DataFrame(
        [
            {k: u[k] for k in ("direction", "transform", "model", "draw", "single", "double", "n_test", "n_pairs")}
            for u in units
            if u["kind"] == "transfer"
        ]
    )
    few_shot = pd.DataFrame(
        [
            {"direction": u["direction"], "transform": u["transform"], "model": u["model"], "draw": u["draw"], **f}
            for u in units
            if u["kind"] == "transfer"
            for f in u["few_shot"]
        ]
    )
    reference = pd.DataFrame(
        [
            {k: u[k] for k in ("domain", "model", "seed", "fold", "single", "double", "n_test", "n_pairs")}
            for u in units
            if u["kind"] == "reference"
        ]
    )
    return transfer, few_shot, reference


def reference_values(reference, domain: str, model: str) -> tuple[float | None, float | None]:
    """Mean single-tap and double-tap accuracy (percent) of the in-session reference: all test taps
    and pairs of the folds of each seed, then the mean over the seeds."""
    if reference.empty:
        return None, None
    part = reference[(reference.domain == domain) & (reference.model == model)]
    if part.empty:
        return None, None
    single, double = [], []
    for _, seed in part.groupby("seed"):
        single.append((seed.single * seed.n_test).sum() / seed.n_test.sum())
        pairs = seed[seed.n_pairs > 0]
        if len(pairs):
            double.append((pairs.double * pairs.n_pairs).sum() / pairs.n_pairs.sum())
    return 100 * float(np.mean(single)), (100 * float(np.mean(double)) if double else None)


def percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def plot_few_shot(few_shot, transfer, reference, setup: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order
    directions = [d for d in DIRECTIONS if d in set(few_shot.direction)]
    models = [m for m in MODELS if m in set(few_shot.model)]
    weight = max(few_shot.weight)
    figure, axes = plt.subplots(
        len(models), len(directions), figsize=(4.2 * len(directions), 3.6 * len(models)), sharey=True, squeeze=False
    )
    shots = sorted(set(few_shot.shots))
    positions = {0: 0, **{s: i + 1 for i, s in enumerate(shots)}}
    for r, model in enumerate(models):
        for c, direction in enumerate(directions):
            axis = axes[r, c]
            for colour, transform in zip(colours, TRANSFORMS):
                part = few_shot[
                    (few_shot.direction == direction)
                    & (few_shot.model == model)
                    & (few_shot["transform"] == transform)
                    & (few_shot.weight == weight)
                ]
                if part.empty:
                    continue
                base = transfer[
                    (transfer.direction == direction) & (transfer.model == model) & (transfer["transform"] == transform)
                ]
                means = [100 * base.single.mean()] + [100 * part[part.shots == s].single.mean() for s in shots]
                axis.plot(
                    [positions[s] for s in [0, *shots]],
                    means,
                    color=colour,
                    linewidth=2,
                    marker="o",
                    markersize=5,
                    label=TRANSFORM_TITLES[transform],
                )
            none_w1 = few_shot[
                (few_shot.direction == direction)
                & (few_shot.model == model)
                & (few_shot["transform"] == "none")
                & (few_shot.weight == 1.0)
            ]
            if weight != 1.0 and not none_w1.empty:
                base = transfer[
                    (transfer.direction == direction) & (transfer.model == model) & (transfer["transform"] == "none")
                ]
                means = [100 * base.single.mean()] + [100 * none_w1[none_w1.shots == s].single.mean() for s in shots]
                axis.plot(
                    [positions[s] for s in [0, *shots]],
                    means,
                    color="#666666",
                    linewidth=1.5,
                    linestyle="--",
                    label="no adaptation, weight 1",
                )
            target = DIRECTIONS[direction][1]
            in_session, _ = reference_values(reference, target, model)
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
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    figure.suptitle(
        f"Few-shot calibration, weight {weight:g}, mean of {setup['draws']} draws (k = 0: whole target domain)",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0.1, 1, 0.96))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_report(output: Path) -> Path:
    """Write `report.md`, the CSV tables and `few_shot.png` from the unit files of `output`."""
    output = Path(output)
    setup = json.loads((output / "setup.json").read_text())
    transfer, few_shot, reference = tables(read_units(output))
    if transfer.empty:
        raise ValueError(f"no transfer result under {output / 'units'}")
    transfer.to_csv(output / "transfer.csv", index=False)
    few_shot.to_csv(output / "few_shot.csv", index=False)
    reference.to_csv(output / "reference.csv", index=False)
    models = [m for m in MODELS if m in set(transfer.model)]
    directions = [d for d in DIRECTIONS if d in set(transfer.direction)]
    transforms = [t for t in TRANSFORMS if t in set(transfer["transform"])]
    lines = [
        "# Session transfer of the classical models",
        "",
        "**This is a laptop check with `--quick`, not a result.**" if setup["quick"] else "",
        "",
        (
            f"Data: `{setup['data']}`. Boards A, B and C, microphone and IMU, handcrafted features and time differences, "
            f"4 x 2 zones (chance level 12.5 %), knuckle taps (`finger=knuckle` for session 1). Models: {', '.join(models)}, "
            "with the pipelines of `touchwood.sweep`. The inner folds of the sweep choose the hyperparameters on the "
            "source domain only. The domain statistics of the methods use every tap of the target domain without "
            "labels, also the test taps (transductive setting: an installed device records unlabelled taps of the "
            "new session)."
        ),
        "",
        "Domains (eligible taps):",
        "",
        *[f"- `{name}`: {count} taps" for name, count in setup["domain_taps"].items()],
        *[f"- {note}" for note in setup["notes"]],
        "",
        (
            f"Each transfer value is the mean ± standard deviation over {setup['draws']} draws (the random forest seed, "
            "the seed of the inner folds and the calibration taps). Draws 0, 1 and 2 use the seeds of the sweep. "
            f"The in-session reference is the cross-validation of the sweep on the target domain alone "
            f"({setup['reference_seeds']} seed(s), grouped by tap point). Double tap: the two taps of a pair "
            "(`tap_pair`), mean of the class probabilities. Accuracies in percent. The reference tests on tap "
            "points that its training taps do not contain. A transfer tests on the points of the source domain, "
            "in another session or pass, so a transfer can score above the reference."
        ),
        "",
        "## Without calibration",
        "",
    ]
    for direction in directions:
        source, target = DIRECTIONS[direction]
        header = ["Method"] + [f"{m} {kind}" for m in models for kind in ("single", "double")]
        rows = []
        for transform in transforms:
            row = [TRANSFORM_TITLES[transform]]
            for model in models:
                part = transfer[
                    (transfer.direction == direction) & (transfer.model == model) & (transfer["transform"] == transform)
                ]
                row += [mean_std(part.single), mean_std(part.double)]
            rows.append(row)
        reference_row = ["in-session reference (target alone)"]
        for model in models:
            reference_row += [percent(v) for v in reference_values(reference, target, model)]
        rows.append(reference_row)
        part = transfer[transfer.direction == direction]
        lines += [
            f"### {direction}: train on `{source}`, test on `{target}`",
            "",
            f"{int(part.n_test.iloc[0])} test taps, {int(part.n_pairs.iloc[0])} test pairs.",
            "",
            markdown_table(header, rows),
            "",
        ]
        check = part[(part.model == "rf") & (part["transform"] == "none") & (part.draw < 3)]
        if direction in ("session2_to_session1", "session1_to_session2") and len(check):
            lines += [
                (
                    f"Comparison with the sweep: `rf`, no adaptation, draws 0-2: {100 * check.single.mean():.1f} %. "
                    "Without `--quick`, these are the units of `sweep.py --test-session` for this configuration and the seeds 0-2."
                ),
                "",
            ]
    if not few_shot.empty:
        shots = sorted(set(few_shot.shots))
        lines += [
            "## Few-shot calibration",
            "",
            (
                "k labelled taps per zone of the target domain join the training taps with the weight w. In each zone, "
                "the calibration taps come from k different tap points. The test taps are the target taps of the other "
                "points, so the test set changes with each draw and each k. The column `gain` is the mean difference "
                "between the calibrated model and the model without calibration on the same test taps, at the largest k. "
                "The same draw gives the same calibration taps to every method and model."
            ),
            "",
            "![Few-shot calibration](few_shot.png)",
            "",
        ]
        for metric, title in (("single", "single tap"), ("double", "double tap")):
            lines += [f"### Accuracy, {title}", ""]
            for direction in directions:
                header = ["Model", "Method", "w", "k = 0"] + [f"k = {s}" for s in shots] + [f"gain at k = {shots[-1]}"]
                rows = []
                for model in models:
                    for transform in transforms:
                        base = transfer[
                            (transfer.direction == direction)
                            & (transfer.model == model)
                            & (transfer["transform"] == transform)
                        ]
                        for weight in sorted(set(few_shot.weight)):
                            part = few_shot[
                                (few_shot.direction == direction)
                                & (few_shot.model == model)
                                & (few_shot["transform"] == transform)
                                & (few_shot.weight == weight)
                            ]
                            if part.empty:
                                continue
                            last = part[part.shots == shots[-1]].dropna(subset=[metric, f"base_{metric}"])
                            gain = 100 * (last[metric] - last[f"base_{metric}"]).mean() if len(last) else None
                            rows.append(
                                [model, TRANSFORM_TITLES[transform], f"{weight:g}", mean_std(base[metric])]
                                + [mean_std(part[part.shots == s][metric]) for s in shots]
                                + ["-" if gain is None else f"{gain:+.1f}"]
                            )
                lines += [f"#### {direction}", "", markdown_table(header, rows), ""]
        plot_few_shot(few_shot, transfer, reference, setup, output / "few_shot.png")
    lines += [
        "## Files",
        "",
        "- `transfer.csv`: one row per direction, method, model and draw, without calibration;",
        "- `few_shot.csv`: one row per direction, method, model, draw, k and w;",
        "- `reference.csv`: one row per domain, model, seed and fold of the in-session reference;",
        "- `units/`: one JSON file per task;",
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


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(HOST / "data" / "raw"), help="recordings root with both sessions")
    parser.add_argument("--output", type=Path, required=True, help="folder of the unit files and the report")
    parser.add_argument("--workers", type=int, default=1, help="worker processes, one thread each")
    parser.add_argument("--quick", action="store_true", help="small run for a laptop check (not a result)")
    parser.add_argument("--draws", type=int, help="random draws per method (default 10, quick 2)")
    parser.add_argument("--shots", type=numbers(int), help="calibration taps per zone (default 1,2,4,8; quick 1,4)")
    parser.add_argument("--weights", type=numbers(float), help="calibration tap weights (default 1,10; quick 10)")
    parser.add_argument("--reference-seeds", type=int, help="seeds of the in-session reference (default 3, quick 1)")
    parser.add_argument("--models", type=names(MODELS), default=MODELS, help="comma-separated: rf, logreg")
    parser.add_argument("--transforms", type=names(TRANSFORMS), default=TRANSFORMS, help=", ".join(TRANSFORMS))
    parser.add_argument("--directions", type=names(tuple(DIRECTIONS)), default=tuple(DIRECTIONS))
    parser.add_argument("--exclude-guided", action="store_true", help="leave the guided takes of session 2 out")
    parser.add_argument("--report-only", action="store_true", help="write the report from the existing unit files")
    arguments = parser.parse_args(argv)
    defaults = SETTINGS["quick" if arguments.quick else "full"]
    for name, value in defaults.items():
        if getattr(arguments, name) is None:
            setattr(arguments, name, value)
    if arguments.draws < 1 or arguments.reference_seeds < 0:
        parser.error("--draws must be 1 or more and --reference-seeds 0 or more")
    return arguments


def check_setup(output: Path, setup: dict) -> None:
    """Stop if the output folder holds units of a run with other options."""
    path = output / "setup.json"
    if path.exists():
        previous = json.loads(path.read_text())
        keys = (
            "data",
            "quick",
            "draws",
            "shots",
            "weights",
            "reference_seeds",
            "exclude_guided",
            "inner_folds",
            "outer_folds",
        )
        changed = [k for k in keys if previous.get(k) != setup.get(k)]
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
        except (OSError, ValueError) as error:
            print(f"cannot write the report: {error}", file=sys.stderr)
            return 2
        return 0
    plan = S.Plan.quick_plan() if arguments.quick else S.Plan()
    print(f"loading {arguments.data}", flush=True)
    started = time.monotonic()
    dataset = S.Dataset(
        *S.load_raw(arguments.data),
        source=arguments.data,
        conditions=("knuckle",),
        condition_aliases={"finger": "knuckle"},
    )
    experiment = build_experiment(dataset, include_guided=not arguments.exclude_guided)
    del dataset
    print(f"loaded in {time.monotonic() - started:.0f} s; {len(experiment.y)} eligible taps", flush=True)
    setup = {
        "data": str(arguments.data),
        "quick": arguments.quick,
        "draws": arguments.draws,
        "shots": list(arguments.shots),
        "weights": list(arguments.weights),
        "reference_seeds": arguments.reference_seeds,
        "exclude_guided": arguments.exclude_guided,
        "inner_folds": plan.inner_folds,
        "outer_folds": plan.outer_folds,
        "domain_taps": {name: len(rows) for name, rows in experiment.domains.items()},
        "notes": experiment.notes,
    }
    try:
        check_setup(output, setup)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    tasks = build_tasks(
        experiment,
        plan,
        directions=arguments.directions,
        transforms=arguments.transforms,
        models=arguments.models,
        draws=arguments.draws,
        reference_seeds=arguments.reference_seeds,
    )
    failed = run_tasks(tasks, arguments.workers, (experiment, plan, arguments.shots, arguments.weights, output))
    seconds = [u["seconds"] for u in read_units(output)]
    print(f"task time: {sum(seconds) / 3600:.2f} h on one thread, longest task {max(seconds, default=0):.0f} s")
    print(f"report: {write_report(output)}")
    print(f"total {time.monotonic() - started:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
