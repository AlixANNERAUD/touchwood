"""Run the board kernels on the Cortex-M4 in Unicorn."""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from direct import FIRMWARE, SCRATCH, prepare
from emulate import run

HOST = FIRMWARE.parent / "host"
sys.path.insert(0, str(HOST / "scripts"))
from inference_parity import AUDIO_LEN, IMU_LEN, PRE, ZONES, host_imu_start

SESSION = "20261208_table1_s2"
TAKE = "sequence_pass1_2taps_rowmajor"


def session_windows(data: Path, work: Path, target: Path) -> Path:
    """Take eight labelled taps across the first pass on board B."""
    folder = data / SESSION
    with (folder / f"{TAKE}_labels.csv").open(newline="") as file:
        labels = list(csv.DictReader(file))
    indices = np.linspace(0, len(labels) - 1, 8, dtype=int)
    onsets = np.array([round(float(labels[index]["onset_B"])) for index in indices])
    with np.load(folder / f"B_{TAKE}_165039.npz") as take:
        audio, imu = take["audio"], take["imu"]
        starts = host_imu_start(take, onsets)
        windows = [
            np.concatenate([audio[onset - PRE : onset - PRE + AUDIO_LEN], imu[start : start + IMU_LEN].ravel()])
            for onset, start in zip(onsets, starts)
        ]
    inputs, outputs = work / "inputs.bin", work / "outputs.bin"
    np.asarray(windows, dtype="<i2").tofile(inputs)
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=HOST / "inference-check", check=True)
    subprocess.run(
        [
            target / "release/inference-check",
            "windows",
            FIRMWARE / "inference/models",
            inputs,
            outputs,
            "--prior-taps",
            "1",
        ],
        check=True,
    )
    scores = np.fromfile(outputs, dtype="<f4").reshape(len(windows), -1)[:, -ZONES:]
    records = work / "records.bin"
    with records.open("wb") as file:
        for window, probabilities in zip(windows, scores):
            file.write(window.astype("<i2").tobytes())
            file.write(np.rint(probabilities * 256 - 128).astype("i1").tobytes())
    return records


def verify(text: str) -> None:
    expected = json.loads((FIRMWARE / "benchmark/models/expected.json").read_text())["parts"]
    remaining = set(expected)
    for line in text.splitlines():
        if line.startswith("width-"):
            name, _, checksums = line.partition(" fnv1a=")
            name = name.split()[0]
            if name not in remaining:
                raise SystemExit(f"Unexpected or duplicate part {name}")
            remaining.remove(name)
            wanted = "[" + ", ".join(expected[name]["fnv1a"]) + "]"
            if checksums != wanted:
                raise SystemExit(f"{name} returned {checksums}, expected {wanted}")
    if remaining:
        raise SystemExit(f"Missing parts {sorted(remaining)}")
    if (
        "self-test passed" not in text
        or text.count("session 2 window ") != 8
        or "random input checks passed" not in text
    ):
        raise SystemExit("Incomplete inference checks")


def reference(directory: Path) -> bytes:
    return subprocess.check_output(
        ["cargo", "run", "--release", "--locked", "--bin", "reference", "--manifest-path", directory / "Cargo.toml"],
        cwd=HOST,
    )


def default_data() -> Path:
    local = HOST / "data/raw"
    if (local / SESSION).is_dir():
        return local
    # Linked worktrees omit the untracked recordings. Try the main checkout.
    repository = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=HOST,
        capture_output=True,
        check=False,
        text=True,
    )
    if repository.returncode == 0:
        return Path(repository.stdout.strip()).parent / "host/data/raw"
    return local


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="raw data directory with session 2")
    parser.add_argument("--direct", action="store_true", help="test the direct nine-tap convolution")
    arguments = parser.parse_args()
    data = arguments.data or default_data()
    if not (data / SESSION).is_dir():
        parser.error(f"Cannot find {data / SESSION}. Use --data to give the raw data directory.")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as directory:
        work = Path(directory)
        target = SCRATCH / ("emulation-direct-target" if arguments.direct else "emulation-target")
        os.environ.update(TMPDIR=directory, CARGO_TARGET_DIR=str(target))
        records = session_windows(data, work, target)
        os.environ["SESSION_WINDOWS"] = str(records)
        outputs = work / "portable.bin"
        project = FIRMWARE / "emulation"
        baseline = reference(project)
        outputs.write_bytes(baseline)
        if arguments.direct:
            project = prepare(work, emulation=True)
            if reference(project) != baseline:
                raise SystemExit("The direct convolution changed the portable outputs")
        os.environ["PORTABLE_OUTPUTS"] = str(outputs)
        subprocess.run(["cargo", "build", "--release", "--locked", "--bin", "emulation"], cwd=project, check=True)
        image = target / "thumbv7em-none-eabihf/release/emulation"
        verify(run(image, profile=False))
        print("All checksums and head outputs match.")
        profile = run(image, profile=True)
        if profile.count("profile width-") != 6:
            raise SystemExit("Incomplete instruction counts")


if __name__ == "__main__":
    main()
