"""Compare the compression techniques on the tap CNN with one cross-validation.

    python scripts/compression.py train --data data/raw --output ~/compression --workers 15
    python scripts/compression.py export --output ~/compression --workers 15
    python scripts/compression.py report --output ~/compression

`train` needs the environment of `host/`. `export` needs the environment of `firmware-export/`
(`PYTHONPATH=src`), which runs on x86-64 Linux and on macOS arm64 only. `report` runs in both.

Data: the knuckle taps of one session with four boards, the 4 x 2 grid and the inputs of
`scripts/train_single_board.py`. Each seed gives one cross-validation with outer folds grouped by tap
point. All the variants of a seed and a fold use the same training, validation and test taps.

| Variant | Model |
|---|---|
| `reference` | CNN of the boards A, B and C, width 1 |
| `finetuned` | `reference` trained again without a constraint: control of the pruning and of the clustering |
| `pruned-<s>` | `reference` with the share `s` of the weights of each layer at zero, trained again |
| `clustered-<k>` | `reference` with `k` values for each layer, trained again |
| `channels-<a>-<b>` | `reference` with `a` and `b` channels in the first two audio convolutions, trained again |
| `scratch-<a>-<b>` | the shape of `channels-<a>-<b>`, trained from the start |
| `retrained-<a>-<b>` | `scratch-<a>-<b>` trained again, as `finetuned`: control of the channel removal |
| `teacher` | CNN of the boards A, B, C and D, width 2 |
| `single` | CNN of the board B, width 1: control of the distillation |
| `distilled` | `single` with the labels and the probabilities of `teacher` |

The options of the techniques are constants of this file, chosen before the first run. The report shows
all the variants. To choose a variant from its test accuracy gives an optimistic value.

`train` writes one folder for each variant, seed and fold, in the layout of `--save-fits`, with `result.json`.
`export` adds `int8.json`: the int8 accuracy, the size of the `.tflite` files and of their zip archive, and
the share of zeros. `reference` also gets the size of its float `.tflite` files. Both commands skip the
finished folders. They do not compare the options or the version of the code of these folders: use a new
output folder after a change, or delete the `int8.json` files after a change of the export. `report` writes
`report.md` and `report.json`.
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
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

SESSION = "20261208_table1_s2"
STUDENT_BOARDS, TEACHER_BOARDS, SINGLE_BOARD = "ABC", "ABCD", "B"
SPARSITIES = (0.5, 0.7, 0.8, 0.9)
CLUSTERS = (8, 16, 32)
AUDIO_CHANNELS = ((12, 24), (8, 16))
LEARNING_RATE = 0.01
TEACHER_WIDTH = 2.0
ACCURACIES = ("single", "double", "band_single", "band_double")

_EXPERIMENTS: dict = {}


def load_experiments(data: Path, session: str) -> dict:
    from train_single_board import Experiment

    experiments = {
        boards: Experiment(data, session, boards) for boards in (STUDENT_BOARDS, TEACHER_BOARDS, SINGLE_BOARD)
    }
    teacher = experiments[TEACHER_BOARDS]
    for boards, experiment in experiments.items():
        if any(
            not np.array_equal(getattr(experiment, name), getattr(teacher, name)) for name in ("rows", "y", "point")
        ):
            raise ValueError(f"the boards {boards} do not have the same taps as the boards {TEACHER_BOARDS}")
    return experiments


def variants() -> list[str]:
    channels = [f"{first}-{second}" for first, second in AUDIO_CHANNELS]
    return [
        "reference",
        "finetuned",
        *(f"pruned-{sparsity:g}" for sparsity in SPARSITIES),
        *(f"clustered-{clusters}" for clusters in CLUSTERS),
        *(f"channels-{name}" for name in channels),
        *(f"scratch-{name}" for name in channels),
        *(f"retrained-{name}" for name in channels),
        "teacher",
        "single",
        "distilled",
    ]


class Unit:
    """The fits of one seed and one outer fold."""

    def __init__(self, experiments: dict, output: Path, seed: int, fold: int, folds: int, epochs: int | None):
        from touchwood import sweep as S

        self.experiments, self.output, self.seed, self.fold = experiments, output, seed, fold
        self.epochs = epochs
        first = experiments[STUDENT_BOARDS]
        rows = first.rows
        train, test = S.make_folds(first.y[rows], first.point[rows], folds, seed)[fold]
        self.train, self.test = rows[train], rows[test]
        self.inputs = {
            boards: experiment.standardised(experiment.statistics(self.train))
            for boards, experiment in experiments.items()
        }
        self.fits: dict = {}
        self.saved_inputs: dict[str, Path] = {}

    def directory(self, variant: str) -> Path:
        return self.output / "fits" / variant / f"seed{self.seed}-fold{self.fold}"

    def fit(self, boards: str, *, fine_tuning: bool = False, **options):
        from types import SimpleNamespace

        from touchwood import sweep as S
        from touchwood.torch_cnn import CNN_EPOCHS, fit_cnn

        experiment = self.experiments[boards]
        split = SimpleNamespace(y=experiment.y, groups=experiment.point)
        self.fit_rows, validation_rows = S.cnn_validation_split(split, self.train, self.seed)
        zones = 8
        return fit_cnn(
            self.inputs[boards],
            self.fit_rows,
            validation_rows,
            experiment.y[self.fit_rows],
            experiment.y[validation_rows],
            np.arange(zones),
            boards=tuple(boards),
            sensors="both",
            seed=self.seed,
            learning_rate=S.CNN_FINE_TUNING_LEARNING_RATE if fine_tuning else LEARNING_RATE,
            n_zones=zones,
            epochs=self.epochs or (S.CNN_FINE_TUNING_EPOCHS if fine_tuning else CNN_EPOCHS),
            **options,
        )

    def fitted(self, variant: str):
        """The fit of a variant that other variants start from. It trains once."""
        if variant not in self.fits:
            self.fits[variant] = self.train_variant(variant)
        return self.fits[variant]

    def train_variant(self, variant: str):
        import torch

        from touchwood import compression
        from touchwood.torch_cnn import Distillation, tensor_inputs

        name, *values = variant.split("-")
        if name == "reference":
            return self.fit(STUDENT_BOARDS)
        if name == "teacher":
            return self.fit(TEACHER_BOARDS, width=TEACHER_WIDTH)
        if name == "single":
            return self.fit(SINGLE_BOARD)
        if name == "scratch":
            return self.fit(STUDENT_BOARDS, audio_channels=(int(values[0]), int(values[1])))
        if name == "distilled":
            teacher = self.fitted("teacher")
            # The fit rows are the same for all the boards: they depend on the points and on the seed.
            tensors = tensor_inputs({key: value[self.fit_rows] for key, value in self.inputs[TEACHER_BOARDS].items()})
            with torch.inference_mode():
                logits = teacher.model.eval()(tensors)["zone"].numpy()
            return self.fit(SINGLE_BOARD, distillation=Distillation(logits))
        if name == "retrained":
            return self.fit(
                STUDENT_BOARDS, fine_tuning=True, initial=self.fitted(variant.replace("retrained", "scratch")).model
            )
        source = self.fitted("reference").model
        if name == "finetuned":
            constraint = None
        elif name == "pruned":
            constraint = compression.MagnitudePruning(source, float(values[0]))
        elif name == "clustered":
            constraint = compression.WeightClustering(source, int(values[0]))
        elif name == "channels":
            source = compression.remove_audio_channels(source, (int(values[0]), int(values[1])))
            constraint = None
        else:
            raise ValueError(f"unknown variant {variant}")
        return self.fit(STUDENT_BOARDS, fine_tuning=True, initial=source, constrain=constraint)

    def save(self, variant: str, result) -> dict:
        """Save the fit, then its result. The result file marks a finished folder."""
        from touchwood.compression import parameter_count, tap_accuracies, zero_share
        from touchwood.torch_export import save_export_inputs

        boards = "".join(result.model.boards)
        experiment, directory = self.experiments[boards], self.directory(variant)
        save_export_inputs(result, self.inputs[boards], self.fit_rows, self.test, directory, reference_operators=False)
        # The variants with the same boards have the same taps. A hard link stores them once.
        first = self.saved_inputs.setdefault(boards, directory)
        if first != directory:
            for name in ("calibration.npz", "test.npz"):
                (directory / name).unlink()
                os.link(first / name, directory / name)
        position = np.full(len(experiment.y), -1)
        position[self.test] = np.arange(len(self.test))
        pairs = position[experiment.dataset.pairs]
        taps = {
            "zone": experiment.y[self.test].tolist(),
            "pairs": pairs[(pairs >= 0).all(axis=1)].tolist(),
            "outside_band": np.isin(self.test, experiment.outside).tolist(),
        }
        scores = result.predict(self.inputs[boards], self.test)
        summary = {
            "variant": variant,
            "boards": boards,
            "seed": self.seed,
            "fold": self.fold,
            "n_fit": len(self.fit_rows),
            "epochs": result.epochs,
            "best_epoch": result.best_epoch,
            "parameters": parameter_count(result.model),
            "zeros": 100 * zero_share(result.model),
            **tap_accuracies(scores, taps["zone"], taps["pairs"], taps["outside_band"]),
            "taps": taps,
        }
        write_json(directory / "result.json", summary)
        return summary


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.part")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)


def train_unit(task: tuple) -> str:
    output, seed, fold, folds, epochs, names = task
    unit = Unit(_EXPERIMENTS, output, seed, fold, folds, epochs)
    todo = [name for name in names if not (unit.directory(name) / "result.json").exists()]
    lines = []
    for name in todo:
        summary = unit.save(name, unit.fitted(name))
        lines.append(
            f"seed {seed} fold {fold} {name}: double {summary['double']:.1f} band {summary['band_double']:.1f}"
        )
        # Other variants start from these fits.
        if name not in ("reference", "teacher") and not name.startswith("scratch"):
            del unit.fits[name]
    return "\n".join(lines) or f"seed {seed} fold {fold}: already done"


def train(arguments: argparse.Namespace) -> int:
    global _EXPERIMENTS  # the forked workers read the loaded data
    _EXPERIMENTS = load_experiments(arguments.data, arguments.session)
    print(f"{len(_EXPERIMENTS[STUDENT_BOARDS].rows)} taps of {arguments.session}", flush=True)
    tasks = [
        (arguments.output, seed, fold, arguments.folds, arguments.epochs, arguments.variants)
        for seed in arguments.seeds
        for fold in range(arguments.folds)
    ]
    with ProcessPoolExecutor(arguments.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for lines in pool.map(train_unit, tasks):
            print(lines, flush=True)
    return 0


def export_fit(directory: Path) -> str:
    """Export one fit to int8 and measure its accuracy and its size."""
    from touchwood.compression import tap_accuracies, zip_bytes
    from touchwood.torch_export import float_parts_of_saved_fit, quantise_saved_fit

    result = json.loads((directory / "result.json").read_text())
    with redirect_stdout(sys.stderr):
        parts, _, _, scores = quantise_saved_fit(directory)
        float_parts = float_parts_of_saved_fit(directory) if result["variant"] == "reference" else None
    taps = result["taps"]
    exported = {
        **tap_accuracies(scores, taps["zone"], taps["pairs"], taps["outside_band"]),
        "tflite_bytes": {name: len(content) for name, content in parts.items()},
        "zip_bytes": zip_bytes(parts),
    }
    if float_parts is not None:
        exported["float_tflite_bytes"] = {name: len(content) for name, content in float_parts.items()}
        exported["float_zip_bytes"] = zip_bytes(float_parts)
    write_json(directory / "int8.json", exported)
    return f"{directory.parent.name} {directory.name}: double {exported['double']:.1f}"


def finished_fits(output: Path) -> list[Path]:
    return sorted(path.parent for path in (output / "fits").glob("*/*/result.json"))


def export(arguments: argparse.Namespace) -> int:
    todo = [directory for directory in finished_fits(arguments.output) if not (directory / "int8.json").exists()]
    print(f"{len(todo)} fits to export", flush=True)
    # A new process for each fit frees the memory of the converter.
    with ProcessPoolExecutor(
        arguments.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        for line in pool.map(export_fit, todo):
            print(line, flush=True)
    return 0


def summarise(output: Path) -> dict[str, dict]:
    """The mean of each variant over its seeds and folds, and its paired difference to its control."""
    fits: dict[str, dict] = {}
    for directory in finished_fits(output):
        fit = json.loads((directory / "result.json").read_text())
        del fit["taps"]
        path = directory / "int8.json"
        fit["int8"] = json.loads(path.read_text()) if path.exists() else None
        fits.setdefault(directory.parent.name, {})[directory.name] = fit
    summary = {}
    for variant in variants():
        if variant not in fits:
            continue
        units = fits[variant]
        exported = [unit["int8"] for unit in units.values()]
        complete = all(exported)
        control = {"distilled": "single", "single": None, "teacher": None, "reference": None}.get(variant, "reference")
        if variant.startswith("channels"):
            # `channels` has a second training, so its control has one too.
            control = variant.replace("channels", "retrained")
        elif variant.startswith("retrained"):
            control = variant.replace("retrained", "scratch")
        elif variant.startswith(("pruned", "clustered")):
            # These variants train longer than `reference`. `finetuned` has the same training without the constraint.
            control = "finetuned"
        row = {
            "units": len(units),
            "boards": next(iter(units.values()))["boards"],
            "parameters": next(iter(units.values()))["parameters"],
            "zeros": float(np.mean([unit["zeros"] for unit in units.values()])),
            "float": {name: float(np.nanmean([unit[name] for unit in units.values()])) for name in ACCURACIES},
            "control": control,
        }
        if complete:
            row["int8"] = {name: float(np.nanmean([unit[name] for unit in exported])) for name in ACCURACIES}
            row["tflite_bytes"] = float(np.mean([sum(unit["tflite_bytes"].values()) for unit in exported]))
            row["zip_bytes"] = float(np.mean([unit["zip_bytes"] for unit in exported]))
            if variant == "reference":
                row["float_tflite_bytes"] = float(
                    np.mean([sum(unit["float_tflite_bytes"].values()) for unit in exported])
                )
                row["float_zip_bytes"] = float(np.mean([unit["float_zip_bytes"] for unit in exported]))
        if control in fits and fits[control].keys() == units.keys():
            # The folds of a seed share training taps, so one value for each seed is the independent unit.
            seeds = sorted({unit["seed"] for unit in units.values()})
            for name in ("double", "band_double"):
                gains = [
                    np.nanmean(
                        [unit[name] - fits[control][key][name] for key, unit in units.items() if unit["seed"] == seed]
                    )
                    for seed in seeds
                ]
                row[f"{name}_gain"] = float(np.mean(gains))
                row[f"{name}_gain_range"] = [float(min(gains)), float(max(gains))]
        summary[variant] = row
    return summary


def report_text(summary: dict[str, dict]) -> str:
    def accuracy(values: dict | None) -> str:
        return f"{values['double']:.1f} / {values['band_double']:.1f}" if values else "not exported"

    def kilobytes(value: float | None) -> str:
        return "" if value is None else f"{value / 1024:.1f}"

    def gain(row: dict, name: str) -> str:
        if f"{name}_gain" not in row:
            return ""
        low, high = row[f"{name}_gain_range"]
        return f"{row[f'{name}_gain']:+.1f} ({low:+.1f} to {high:+.1f})"

    lines = [
        "# Compression of the tap CNN",
        "",
        "Accuracy in percent with double taps, all taps / outside the dead band. Mean over the seeds and folds.",
        "The gain is the float accuracy minus the one of the control on the same folds: mean and range over the seeds.",
        "",
        (
            "| Variant | Boards | Fits | Parameters | Zeros (%) | Float | int8 | `.tflite` (KB) | Zip (KB) "
            "| Control | Gain, all taps | Gain, outside the band |"
        ),
        "|---|---|---:|---:|---:|---|---|---:|---:|---|---|---|",
    ]
    for variant, row in summary.items():
        lines.append(
            f"| `{variant}` | {row['boards']} | {row['units']} | {row['parameters']} | {row['zeros']:.0f} "
            f"| {accuracy(row['float'])} | {accuracy(row.get('int8'))} | {kilobytes(row.get('tflite_bytes'))} "
            f"| {kilobytes(row.get('zip_bytes'))} | {row['control'] or ''} | {gain(row, 'double')} "
            f"| {gain(row, 'band_double')} |"
        )
    reference = summary.get("reference", {})
    if "float_tflite_bytes" in reference:
        lines += [
            "",
            (
                f"Float `.tflite` files of `reference`: {kilobytes(reference['float_tflite_bytes'])} KB, "
                f"zip {kilobytes(reference['float_zip_bytes'])} KB."
            ),
        ]
    lines += ["", "The time on the board is not in this table. Measure it with `mise run benchmark`."]
    return "\n".join(lines) + "\n"


def report(arguments: argparse.Namespace) -> int:
    summary = summarise(arguments.output)
    if not summary:
        print(f"no finished fit under {arguments.output}", file=sys.stderr)
        return 2
    write_json(arguments.output / "report.json", summary)
    text = report_text(summary)
    (arguments.output / "report.md").write_text(text)
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("train", train), ("export", export), ("report", report)):
        command = commands.add_parser(name)
        command.set_defaults(function=function)
        command.add_argument("--output", type=Path, required=True)
        if name != "report":
            command.add_argument("--workers", type=int, default=1, help="processes that run at the same time")
        if name == "train":
            command.add_argument("--data", type=Path, default=Path("data/raw"))
            command.add_argument("--session", default=SESSION)
            command.add_argument("--folds", type=int, default=5)
            command.add_argument(
                "--seeds", type=lambda text: [int(seed) for seed in text.split(",")], default=[0, 1, 2]
            )
            command.add_argument("--epochs", type=int, help="limit of every fit, for a short check of the script")
            command.add_argument(
                "--variants",
                type=lambda text: text.split(","),
                default=variants(),
                help="variants to train, separated by commas (default: all)",
            )
    arguments = parser.parse_args(argv)
    if arguments.command == "train" and set(arguments.variants) - set(variants()):
        parser.error(f"unknown variants: {sorted(set(arguments.variants) - set(variants()))}")
    return arguments.function(arguments)


if __name__ == "__main__":
    sys.exit(main())
