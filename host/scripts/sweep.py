"""Compare tap-localisation models with nested cross-validation.

    uv run python scripts/sweep.py --data synthetic --quick --workers 8 --output ~/sweep-quick
    uv run python scripts/sweep.py --list --data data/raw
    uv run python scripts/sweep.py --data data/raw --output results/sweep --workers 20
    uv run python scripts/sweep.py --data data/raw --output results/sweep --shard 0 --shards 2

A configuration is a board subset, a sensor choice (microphone, IMU, both), the use of time
differences between the boards, a zone grid and a model. A unit of work is a configuration, a
seed and an outer fold. Each unit writes one JSON file under `--output`. A unit with a result
file is skipped: run the same command again to continue after a stop.

Every process of one sweep must use the same options (data, zones, models, seeds, folds,
epochs, quick). Only `--shard`, `--workers`, `--output` and `--stop-after` may differ.
`summarise_sweep.py` merges the result files.
"""

import os

# One thread for each worker process. Set before NumPy, scikit-learn and TensorFlow load.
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
import sys
from pathlib import Path

from touchwood import sweep as S

HOST = Path(__file__).resolve().parents[1]


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(HOST / "data" / "raw"), help='recordings root or "synthetic"')
    parser.add_argument("--output", type=Path, help="folder of the result files (default: results/sweep)")
    parser.add_argument("--zones", default="4x2", help="comma-separated zone grids: 4x2, 8x4, 16x8 (default 4x2)")
    parser.add_argument("--models", default=",".join(S.MODELS), help="comma-separated: " + ", ".join(S.MODELS))
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds, 0 to N-1 (default 3)")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument(
        "--cnn-epochs", type=int, default=S.CNN_EPOCHS, help=f"maximum epochs of the CNN (default {S.CNN_EPOCHS})"
    )
    parser.add_argument("--quick", action="store_true", help="small subset for a laptop check (not a result)")
    parser.add_argument("--workers", type=int, default=1, help="worker processes, one thread each")
    parser.add_argument("--shard", type=int, default=0, help="index of this shard, from 0")
    parser.add_argument("--shards", type=int, default=1, help="number of shards")
    parser.add_argument("--stop-after", type=float, help="start no new unit after this many seconds")
    parser.add_argument("--log-every", type=int, default=25, help="log one line every N finished units")
    parser.add_argument("--list", action="store_true", help="print the number of units and a time estimate, then exit")
    return parser.parse_args(argv)


def plan_from(arguments: argparse.Namespace) -> S.Plan:
    if arguments.quick:
        return S.Plan.quick_plan()
    seeds = tuple(range(arguments.seeds))
    return S.Plan(arguments.outer_folds, arguments.inner_folds, seeds, arguments.cnn_epochs)


def hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min"


def print_listing(units, plan, output, workers, shard, shards) -> None:
    mine = S.shard_units(units, plan, shard, shards)
    todo, done = S.pending_units(mine, output)
    measured = S.measured_unit_seconds(output)
    print(f"units in the sweep: {len(units)}")
    print(f"units in shard {shard} of {shards}: {len(mine)} ({done} done, {len(todo)} to run)")
    for model in S.MODELS:
        of_model = [u for u in todo if u.configuration.model == model]
        if not any(u.configuration.model == model for u in mine):
            continue
        estimate = sum(S.estimate_seconds(u, plan) for u in of_model)
        each = f", {estimate / len(of_model):.1f} s each" if of_model else ""
        seen = f", measured mean {measured[model]:.1f} s each" if model in measured else ""
        print(f"  {model:7s} {len(of_model):6d} to run, estimate {hours(estimate)} on one thread{each}{seen}")
    total = sum(S.estimate_seconds(u, plan) for u in todo)
    print(f"estimated work to run: {hours(total)} on one thread, {hours(total / workers)} with {workers} worker(s)")
    print("the estimate uses constants measured on a laptop: see host/cluster/README.md")


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    plan = plan_from(arguments)
    output = arguments.output or HOST / "results" / ("sweep-quick" if plan.quick else "sweep")
    models = arguments.models.split(",")
    unknown = sorted(set(models) - set(S.MODELS))
    if unknown:
        print(f"unknown model: {unknown}", file=sys.stderr)
        return 2
    print(f"loading {arguments.data}", flush=True)
    dataset = S.Dataset(*S.load_raw(arguments.data), source=arguments.data)
    zones = [S.parse_zones(z) for z in arguments.zones.split(",")]
    configurations = S.build_configurations(dataset, zones, models, quick=plan.quick)
    units = S.build_units(configurations, plan, dataset)
    print(f"{dataset.taps} taps, boards {dataset.boards}, {len(configurations)} configurations", flush=True)
    if arguments.list:
        print_listing(units, plan, output, arguments.workers, arguments.shard, arguments.shards)
        return 0
    mine = S.shard_units(units, plan, arguments.shard, arguments.shards)
    report = S.run(dataset, mine, plan, output, arguments.workers, arguments.stop_after, arguments.log_every)
    print(
        f"done {report.done}, already done {report.skipped}, failed {len(report.failed)}, not started {report.not_started}"
    )
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
