"""Compare tap-localisation models with nested cross-validation.

    uv run --extra cpu python scripts/sweep.py --data synthetic --quick --workers 8 --output ~/sweep-quick
    uv run --extra cpu python scripts/sweep.py --list --data data/raw
    uv run --extra cpu python scripts/sweep.py --data data/raw --output results/sweep --workers 20
    uv run --extra cpu python scripts/sweep.py --data data/raw --output results/sweep --shard 0 --shards 2
    uv run --extra cpu python scripts/sweep.py --data data/raw --output results/sweep --test-session 20261208_table1_s2

A configuration is a board subset, a sensor choice (microphone, IMU, both), the use of time
differences between the boards, a zone grid, a model and a training fraction. A unit of work is a configuration, a
seed and an outer fold, held-out session or held-out condition. Each unit writes one JSON file under `--output`.
Run the same command again to continue after a stop. A unit with a valid result file is skipped.

Every process of one sweep must use the same options (data, zones, models, sensors, time
differences, skip-missing, seeds, folds, test session, training fractions, CNN backend, epochs, quick,
save-scores, save-fits, train-exclude-band). Only `--shard`, `--workers`, `--units-per-worker`, `--output`,
`--stop-after` and `--started-at` may differ.

A requested configuration that the data cannot support (for example the IMU configurations when
the loader returns no IMU windows) stops the run with a message. Give `--skip-missing` to leave
these configurations out, or request fewer sensors with `--sensors`. `--list` shows what is left out and why.
`summarise_sweep.py` merges the result files. With `--save-scores`, each file also holds the class scores of
every test tap, and `double_tap_analysis.py` compares ways to combine the two taps of a double tap.
With `--save-fits`, each CNN unit also keeps its final fit, and `export_sweep_fits.py` measures its int8 export.
With `--train-exclude-band`, the models do not train on the taps near an internal zone border.
"""

import os

# Set one thread per worker before NumPy, scikit-learn, PyTorch or TensorFlow load.
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
):
    os.environ[name] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from touchwood import sweep as S
from touchwood.features import TIME_DIFFERENCE_NORMALISATIONS

HOST = Path(__file__).resolve().parents[1]


def training_fractions(text: str) -> tuple[float, ...]:
    """The value of `--train-fractions`: distinct numbers in (0, 1], in the given order."""
    try:
        values = tuple(dict.fromkeys(float(value) for value in text.split(",")))
    except ValueError:
        values = ()
    if not values or not all(0 < value <= 1 for value in values):
        raise argparse.ArgumentTypeError(f"training fractions must be numbers in (0, 1], not {text!r}")
    return values


def condition_names(text: str) -> tuple[str, ...]:
    names = tuple(name.strip() for name in text.split(","))
    if not all(names):
        raise argparse.ArgumentTypeError("each condition name must be nonempty")
    return tuple(sorted(set(names)))


def positive_floats(text: str) -> tuple[float, ...]:
    try:
        values = tuple(dict.fromkeys(float(value) for value in text.split(",")))
    except ValueError:
        values = ()
    if not values or not all(math.isfinite(value) and value > 0 for value in values):
        raise argparse.ArgumentTypeError("enter comma-separated positive, finite numbers")
    return values


def board_subsets(text: str) -> tuple[tuple[str, ...], ...]:
    subsets = tuple(tuple(sorted(subset.strip())) for subset in text.split(","))
    if not all(subsets):
        raise argparse.ArgumentTypeError("each board subset must be nonempty")
    return tuple(dict.fromkeys(subsets))


def condition_alias(text: str) -> tuple[str, str]:
    names = tuple(name.strip() for name in text.split("="))
    if len(names) != 2 or not all(names):
        raise argparse.ArgumentTypeError("use RECORDED=EFFECTIVE for each condition alias")
    return names


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(HOST / "data" / "raw"), help='recordings root or "synthetic"')
    parser.add_argument("--output", type=Path, help="folder of the result files (default: results/sweep)")
    parser.add_argument("--zones", default="4x2", help="comma-separated zone grids: 4x2, 8x4, 16x8 (default 4x2)")
    parser.add_argument("--models", default=",".join(S.DEFAULT_MODELS), help="comma-separated: " + ", ".join(S.MODELS))
    parser.add_argument("--boards", type=board_subsets, help="comma-separated board subsets, for example ABCD,ABC,ABD")
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds, 0 to N-1 (default 3)")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    holdout = parser.add_mutually_exclusive_group()
    holdout.add_argument("--test-session", help="test on this session and train on all other recording sessions")
    holdout.add_argument("--test-condition", help="test on this condition and train on other selected conditions")
    holdout.add_argument(
        "--train-extra-conditions",
        type=condition_names,
        default=(),
        help="comma-separated conditions to add only at training points in each split",
    )
    parser.add_argument(
        "--conditions", type=condition_names, help="comma-separated tap conditions (default all except none)"
    )
    parser.add_argument(
        "--condition-alias",
        action="append",
        type=condition_alias,
        default=[],
        metavar="RECORDED=EFFECTIVE",
        help="rename a recorded condition before selection and splitting (repeatable)",
    )
    parser.add_argument(
        "--min-confidence",
        choices=S.CONFIDENCE_LEVELS,
        default="low",
        help="minimum label grade (default low)",
    )
    parser.add_argument(
        "--train-fractions",
        type=training_fractions,
        help="comma-separated shares of the tap points of each outer training part, in (0, 1] (default 1.0)",
    )
    parser.add_argument(
        "--cnn-epochs", type=int, default=S.CNN_EPOCHS, help=f"maximum epochs of the CNN (default {S.CNN_EPOCHS})"
    )
    parser.add_argument(
        "--cnn-backend", choices=S.CNN_BACKENDS, default=S.DEFAULT_CNN_BACKEND, help="CNN backend (default torch)"
    )
    parser.add_argument("--cnn-widths", type=positive_floats, help="CNN widths, comma-separated (default 0.5,1.0)")
    parser.add_argument(
        "--cnn-learning-rates", type=positive_floats, help="CNN learning rates, comma-separated (default 0.001,0.003)"
    )
    parser.add_argument(
        "--save-scores",
        action="store_true",
        help="store the class scores of every test tap in the result files, for scripts/double_tap_analysis.py. "
        "A result file without scores is computed again",
    )
    parser.add_argument(
        "--save-fits",
        type=Path,
        metavar="DIRECTORY",
        help="save the final fit of each CNN unit for scripts/export_sweep_fits.py (implies --save-scores). "
        "A CNN unit without a complete fit is computed again",
    )
    parser.add_argument(
        "--train-exclude-band",
        type=float,
        metavar="CM",
        help="do not train on the taps whose point is at most CM cm from an internal zone border. "
        "The test taps do not change",
    )
    parser.add_argument("--quick", action="store_true", help="small subset for a laptop check (not a result)")
    parser.add_argument("--workers", type=int, default=1, help="worker processes, one thread each")
    parser.add_argument(
        "--units-per-worker",
        type=int,
        default=1,
        help="CNN units per worker process before replacement (default 1, 0: never replace). "
        "Other models run first and reuse their workers.",
    )
    parser.add_argument("--shard", type=int, default=0, help="index of this shard, from 0")
    parser.add_argument("--shards", type=int, default=1, help="number of shards")
    parser.add_argument(
        "--sensors",
        default=",".join(S.SENSORS),
        help="comma-separated sensors to request: microphone, imu, both (default all)",
    )
    parser.add_argument(
        "--time-differences",
        choices=("both", "with", "without"),
        default="both",
        help="request configurations with, without or both (default both) time differences",
    )
    parser.add_argument(
        "--time-difference-normalisation",
        choices=TIME_DIFFERENCE_NORMALISATIONS,
        default="none",
        help="per-tap: standardise the arrival times of each tap across its boards; both: raw and per-tap values "
        "(default none)",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="leave out the requested configurations that the data cannot support, instead of stopping",
    )
    parser.add_argument(
        "--stop-after",
        type=float,
        help="start no new unit once this many seconds have passed since the start of the job (see --started-at)",
    )
    parser.add_argument(
        "--started-at",
        type=float,
        help="start of the job in seconds since the epoch (date +%%s); default: the start of this process",
    )
    parser.add_argument("--log-every", type=int, default=25, help="log one line every N finished units")
    parser.add_argument("--list", action="store_true", help="print the number of units and a time estimate, then exit")
    arguments = parser.parse_args(argv)
    if arguments.units_per_worker < 0:
        parser.error("--units-per-worker must be 0 (never replace a worker) or more")
    band = arguments.train_exclude_band
    if band is not None and not (math.isfinite(band) and band > 0):
        parser.error("--train-exclude-band must be a positive, finite number of cm")
    if arguments.save_fits is not None and arguments.cnn_backend != "torch":
        parser.error("--save-fits requires --cnn-backend torch")
    held_out = S.holdout_for(arguments.test_session, arguments.test_condition)
    if held_out is not None and arguments.train_fractions is not None:
        parser.error(f"--test-{held_out[0]} and --train-fractions cannot be used together")
    aliases = {}
    for recorded, effective in arguments.condition_alias:
        if recorded in aliases and aliases[recorded] != effective:
            parser.error(f"conflicting aliases for condition {recorded!r}")
        aliases[recorded] = effective
    arguments.condition_alias = aliases
    if arguments.train_fractions is None:
        arguments.train_fractions = (1.0,)
    return arguments


def plan_from(arguments: argparse.Namespace) -> S.Plan:
    plan = (
        S.Plan.quick_plan()
        if arguments.quick
        else S.Plan(arguments.outer_folds, arguments.inner_folds, tuple(range(arguments.seeds)), arguments.cnn_epochs)
    )
    return replace(
        plan,
        train_fractions=arguments.train_fractions,
        test_session=arguments.test_session,
        test_condition=arguments.test_condition,
        cnn_widths=arguments.cnn_widths,
        cnn_learning_rates=arguments.cnn_learning_rates,
        cnn_backend=arguments.cnn_backend,
        save_scores=arguments.save_scores or arguments.save_fits is not None,
        save_fits=None if arguments.save_fits is None else str(arguments.save_fits.expanduser().resolve()),
        train_exclude_band=arguments.train_exclude_band,
    )


def hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"


def print_grid(grid: S.Grid) -> None:
    print(f"{len(grid.configurations)} configurations")
    for title, reasons in (
        ("left out because the data lacks them", grid.missing),
        ("left out by a rule", grid.excluded),
    ):
        for reason, count in reasons.items():
            print(f"  {count} configuration(s) {title}: {reason}")


def print_listing(grid, units, plan, output, workers, shard, shards, skip_missing, *, tap_selection) -> None:
    print_grid(grid)
    if grid.missing and not skip_missing:
        print("a run stops with an error until you request fewer sensors, or give --skip-missing")
    mine = S.shard_units(units, plan, shard, shards)
    todo, done = S.pending_units(mine, output, tap_selection=tap_selection, plan=plan)
    measured = S.measured_unit_seconds(output)
    print(f"units in the sweep: {len(units)}")
    print(f"units in shard {shard} of {shards}: {len(mine)} ({done} done, {len(todo)} to run)")
    model_width = max(map(len, S.MODELS))
    for model in S.MODELS:
        of_model = [u for u in todo if u.configuration.model == model]
        if not any(u.configuration.model == model for u in mine):
            continue
        estimate = sum(S.estimate_seconds(u, plan) for u in of_model)
        each = f", {estimate / len(of_model):.1f} s each" if of_model else ""
        seen = f", measured mean {measured[model]:.1f} s each" if model in measured else ""
        print(
            f"  {model:{model_width}s} {len(of_model):6d} to run, estimate {hours(estimate)} on one thread{each}{seen}"
        )
    total = sum(S.estimate_seconds(u, plan) for u in todo)
    print(f"estimated work to run: {hours(total)} on one thread, {hours(total / workers)} with {workers} worker(s)")
    print("the estimate uses constants measured on a laptop: see host/cluster/README.md")


def main(argv: list[str] | None = None) -> int:
    process_start = time.time()
    arguments = parse_arguments(argv)
    plan = plan_from(arguments)
    output = arguments.output or HOST / "results" / ("sweep-quick" if plan.quick else "sweep")
    models = arguments.models.split(",")
    sensors = tuple(arguments.sensors.split(","))
    unknown = sorted(set(models) - set(S.MODELS)) + sorted(set(sensors) - set(S.SENSORS))
    if unknown:
        print(f"unknown model or sensor: {unknown}", file=sys.stderr)
        return 2
    time_options = {"both": (False, True), "with": (True,), "without": (False,)}[arguments.time_differences]
    print(f"loading {arguments.data}", flush=True)
    try:
        dataset = S.Dataset(
            *S.load_raw(arguments.data),
            source=arguments.data,
            conditions=arguments.conditions,
            condition_aliases=arguments.condition_alias,
            min_confidence=arguments.min_confidence,
            train_extra_conditions=arguments.train_extra_conditions,
        )
        zones = [S.parse_zones(z) for z in arguments.zones.split(",")]
        grid = S.build_grid(
            dataset,
            zones,
            models,
            plan.quick,
            sensors,
            time_options,
            plan.train_fractions,
            plan.outer_folds,
            test_session=plan.test_session,
            test_condition=plan.test_condition,
            board_subsets=arguments.boards,
            time_difference_normalisation=arguments.time_difference_normalisation,
        )
    except (ValueError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 2
    print(f"{dataset.taps} taps, boards {dataset.boards}", flush=True)
    if plan.train_exclude_band is not None:
        for zone_grid in zones:
            zone_of_point = dataset.zone_of_point(zone_grid)
            kept = S.outside_band(dataset, np.arange(dataset.taps), zone_grid, plan.train_exclude_band)
            lost = np.setdiff1d(zone_of_point[dataset.point], zone_of_point[dataset.point[kept]])
            if len(lost):
                print(
                    f"--train-exclude-band {plan.train_exclude_band:g} removes every tap of {len(lost)} zone(s) "
                    f"of the grid {zone_grid[0]}x{zone_grid[1]}",
                    file=sys.stderr,
                )
                return 2
    if arguments.train_extra_conditions:
        tap_grouped = {zone_grid for zone_grid in zones if dataset.points_per_zone(zone_grid) <= 1}
        for configuration in grid.configurations:
            rows = dataset.rows_for(configuration.boards, configuration.uses_imu)
            if dataset.points_per_zone(configuration.zones, dataset.subset_points(rows)) <= 1:
                tap_grouped.add(configuration.zones)
        if tap_grouped:
            names = ", ".join(f"{columns}x{row_count}" for columns, row_count in sorted(tap_grouped))
            print(
                f"Warning: grids {names} group by tap. --train-extra-conditions has no effect in a fold "
                "when every training point also has a held-out tap.",
                file=sys.stderr,
            )
    if not arguments.list and not arguments.skip_missing:
        try:
            grid.check_complete()
        except S.MissingDataError as error:
            print(error, file=sys.stderr)
            return 2
    try:
        units = S.build_units(grid.configurations, plan, dataset)
        if arguments.list:
            print_listing(
                grid,
                units,
                plan,
                output,
                arguments.workers,
                arguments.shard,
                arguments.shards,
                arguments.skip_missing,
                tap_selection=dataset.tap_selection,
            )
            return 0
    except ValueError as error:  # for example too few taps per zone for the outer folds
        print(error, file=sys.stderr)
        return 2
    print_grid(grid)
    mine = S.shard_units(units, plan, arguments.shard, arguments.shards)
    started_at = process_start if arguments.started_at is None else arguments.started_at
    try:
        report = S.run(
            dataset,
            mine,
            plan,
            output,
            arguments.workers,
            arguments.stop_after,
            arguments.log_every,
            started_at=started_at,
            units_per_worker=arguments.units_per_worker or None,
        )
    except (
        S.TapSelectionMismatch,
        S.CNNGridMismatch,
        S.CNNBackendMismatch,
        S.CNNBackendUnavailable,
        S.TrainBandMismatch,
    ) as error:
        print(error, file=sys.stderr)
        return 2
    print(
        f"done {report.done}, already done {report.skipped}, failed {len(report.failed)}, not started {report.not_started}"
    )
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
