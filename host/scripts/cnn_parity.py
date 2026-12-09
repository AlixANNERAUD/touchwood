"""Measure both CNN implementations on the same sweep folds."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path

from sweep import condition_alias, condition_names

from touchwood import sweep

HOST = Path(__file__).resolve().parents[1]
PARAMETERS = {"width": 1.0, "learning_rate": 0.003}
BASELINE_MODELS = ("cnn", "cnn_aug", "cnn_hybrid")


def parse_configuration(text: str) -> sweep.Configuration:
    try:
        boards, sensors, timing, grid, model = text.split("-")
        zones = sweep.parse_zones(grid)
        if (
            not boards
            or len(set(boards)) != len(boards)
            or sensors not in sweep.SENSORS
            or timing not in ("time", "notime")
            or timing == "time"
            and len(boards) < 2
            or model not in BASELINE_MODELS
        ):
            raise ValueError(text)
        return sweep.Configuration(tuple(boards), sensors, timing == "time", zones, model)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid CNN configuration: {text}") from error


def indices(text: str) -> tuple[int, ...]:
    try:
        values = tuple(dict.fromkeys(int(value) for value in text.split(",")))
        if min(values) < 0:
            raise ValueError(text)
        return values
    except ValueError as error:
        raise argparse.ArgumentTypeError("use comma-separated nonnegative integers") from error


def initialise_worker(dataset: sweep.Dataset, plan: sweep.Plan, export_directory: Path | None) -> None:
    global _dataset, _plan, _export_directory
    _dataset, _plan, _export_directory = dataset, plan, export_directory
    import_module("keras")
    import_module("touchwood.torch_cnn")
    sweep.limit_tensorflow_threads()


def compare(unit: sweep.Unit) -> dict:
    import numpy as np

    from touchwood.torch_cnn import fit_cnn

    configuration, seed = unit.configuration, unit.seed
    data = _dataset.for_configuration(configuration)
    rows = data.rows
    fold_count = sweep.outer_fold_count(_dataset, configuration.zones, _plan, rows)
    train, test = sweep.make_folds(data.y[rows], data.groups[rows], fold_count, seed)[unit.fold]
    train, test = rows[train], rows[test]
    started = time.perf_counter()
    keras_predictions = sweep.cnn_fit_predict(data, PARAMETERS, train, test, seed, _plan)
    keras_seconds = time.perf_counter() - started

    started = time.perf_counter()
    fit_rows, validation_rows = sweep.cnn_validation_split(data, train, seed)
    inputs = sweep.cnn_inputs(data, train)
    augment = None
    if configuration.model == "cnn_aug":

        def augment(rows, rng):
            return sweep.augment_cnn_inputs(data, train, rows, rng)

    result = fit_cnn(
        inputs,
        fit_rows,
        validation_rows,
        data.y[fit_rows],
        data.y[validation_rows],
        np.arange(data.n_zones),
        boards=configuration.boards,
        sensors=configuration.sensors,
        seed=seed,
        augment=augment,
        epochs=_plan.cnn_epochs,
        **PARAMETERS,
    )
    scores = result.predict(inputs, test)
    torch_seconds = time.perf_counter() - started

    metrics = {
        "key": unit.key,
        "taps": len(test),
        "keras_accuracy": (keras_predictions == data.y[test]).mean(),
        "keras_seconds": keras_seconds,
        "torch_accuracy": (scores.argmax(axis=1) == data.y[test]).mean(),
        "torch_seconds": torch_seconds,
        "torch_epochs": result.epochs,
    }
    if _export_directory is not None:
        from touchwood.torch_export import save_export_inputs

        save_export_inputs(result, inputs, fit_rows, test, _export_directory)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(HOST / "data" / "raw"))
    parser.add_argument("--configurations", required=True, help="comma-separated sweep configuration keys")
    parser.add_argument("--seeds", type=indices, default=(0, 1, 2), help="comma-separated seed values")
    parser.add_argument("--folds", type=indices, help="comma-separated zero-based folds (default all)")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--conditions", type=condition_names)
    parser.add_argument("--condition-alias", type=condition_alias, action="append", default=[])
    parser.add_argument("--min-confidence", choices=sweep.CONFIDENCE_LEVELS, default="low")
    parser.add_argument(
        "--export-directory", type=Path, help="save one fit and its calibration and test taps for export"
    )
    options = parser.parse_args()
    if options.workers < 1 or options.outer_folds < 2:
        parser.error("use at least one worker and two outer folds")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    try:
        configurations = [parse_configuration(key) for key in options.configurations.split(",")]
        aliases = dict(options.condition_alias)
        if len(aliases) != len(options.condition_alias):
            raise ValueError("use one alias per recorded condition")
        plan = sweep.Plan(outer_folds=options.outer_folds, seeds=options.seeds)
        dataset = sweep.Dataset(
            *sweep.load_raw(options.data),
            source=options.data,
            conditions=options.conditions,
            condition_aliases=aliases,
            min_confidence=options.min_confidence,
        )
        units = []
        for configuration in configurations:
            rows = dataset.for_configuration(configuration).rows
            count = sweep.outer_fold_count(dataset, configuration.zones, plan, rows)
            folds = range(count) if options.folds is None else options.folds
            if max(folds) >= count:
                raise ValueError(f"{configuration.key} has {count} outer folds")
            units.extend(sweep.Unit(configuration, seed, fold) for seed, fold in product(options.seeds, folds))
        if options.export_directory and len(units) != 1:
            raise ValueError("export requires one configuration, seed and fold")
    except (ValueError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))

    def show(results):
        for result in results:
            print(
                "{key} taps={taps} Keras={keras_accuracy:.2%} ({keras_seconds:.2f} s) "
                "PyTorch={torch_accuracy:.2%} ({torch_seconds:.2f} s, {torch_epochs} epochs)".format(**result),
                flush=True,
            )

    if options.workers == 1:
        initialise_worker(dataset, plan, options.export_directory)
        show(map(compare, units))
    else:
        with ProcessPoolExecutor(
            max_workers=min(options.workers, len(units)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialise_worker,
            initargs=(dataset, plan, options.export_directory),
        ) as executor:
            show(executor.map(compare, units))


if __name__ == "__main__":
    main()
