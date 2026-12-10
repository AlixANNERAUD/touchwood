"""Measure the int8 export of every CNN fit that a sweep saved.

    python scripts/export_sweep_fits.py FITS_DIRECTORY OUTPUT_DIRECTORY --workers 96

`FITS_DIRECTORY` is the folder of `sweep.py --save-fits`. Each fit is exported to int8 as
`export_torch_cnn.py` does it, and scored on its own test taps. The script writes one result file
for each fit under `OUTPUT_DIRECTORY`, in the layout of the sweep output: the sweep result of the unit
with the int8 test scores, the int8 accuracies and the size of each `.tflite` part. Run the same command again to continue after a
stop. Run it in the firmware-export environment, one process for each fit.
"""

import os

# Set one thread per worker before NumPy and PyTorch load.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from pathlib import Path

SAVED_RESULT = "result.json"  # `touchwood.sweep.SAVED_RESULT`: this environment does not have scikit-learn.


def export_fit(directory: Path, path: Path, calibration_taps: int) -> dict:
    """Export one saved fit, write its int8 result file, and return the result."""
    from touchwood.torch_export import int8_result, quantise_saved_fit

    result = json.loads((directory / SAVED_RESULT).read_text())
    with redirect_stdout(sys.stderr):
        parts, _, float_scores, int8_scores = quantise_saved_fit(directory, calibration_taps=calibration_taps)
    quantised = int8_result(result, float_scores, int8_scores)
    quantised["tflite_bytes"] = {name: len(content) for name, content in parts.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.part")
    temporary.write_text(json.dumps(quantised))
    temporary.replace(path)
    return quantised


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fits_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="fits that run at the same time (default 1)")
    parser.add_argument("--calibration-taps", type=int, default=500, help="maximum number of fit taps for calibration")
    arguments = parser.parse_args(argv)
    if arguments.workers < 1:
        parser.error("use at least one worker")
    fits = sorted(path.parent for path in arguments.fits_directory.glob(f"*/*/{SAVED_RESULT}"))
    if not fits:
        print(f"no saved fit under {arguments.fits_directory}", file=sys.stderr)
        return 2
    todo = []
    for directory in fits:
        path = arguments.output_directory / directory.parent.name / f"{directory.name}.json"
        if not path.exists():
            todo.append((directory, path))
    print(f"{len(fits)} saved fits, {len(fits) - len(todo)} already done, {len(todo)} to run", flush=True)
    failed = 0
    # A new process for each fit frees the memory of the converter.
    with ProcessPoolExecutor(
        arguments.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        running = {
            pool.submit(export_fit, directory, path, arguments.calibration_taps): directory for directory, path in todo
        }
        for future in as_completed(running):
            directory = running[future]
            try:
                result = future.result()
            except Exception as error:  # noqa: BLE001 - one failed fit must not stop the others
                failed += 1
                print(f"FAILED {directory}: {type(error).__name__}: {error}", flush=True)
                continue
            print(f"{result['unit']}: float {result['float_accuracy']:.4f}, int8 {result['accuracy']:.4f}", flush=True)
    print(f"done {len(todo) - failed}, failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
