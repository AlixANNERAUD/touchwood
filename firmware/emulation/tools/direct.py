"""Build the experimental benchmark in a copy so both Cargo lockfiles stay intact."""

import argparse
import os
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

FIRMWARE = Path(__file__).resolve().parents[2]
SCRATCH = Path.home() / ".cache/touchwood-scratch"
REVISION = "26d7017eb47bb6571c7d8a77f59b705b81bb8391"


def prepare(work: Path, emulation: bool) -> Path:
    # Both versions link the same native CMSIS-NN library. Cargo cannot resolve
    # them as separate optional dependencies in a single workspace.
    root = shutil.copytree(FIRMWARE, work / "firmware", ignore=shutil.ignore_patterns("target", ".venv", "__pycache__"))
    directory = root / "emulation" if emulation else root
    with (directory / "Cargo.toml").open("a") as manifest:
        manifest.write(
            f'\n[patch.crates-io]\nnanoglia = {{ git = "https://github.com/AlixANNERAUD/nanoglia", rev = "{REVISION}" }}\n'
        )
    subprocess.run(["cargo", "tree", "--depth", "0"], cwd=directory, check=True)
    packages = tomllib.loads((directory / "Cargo.lock").read_text())["package"]
    if not any(p["name"] == "nanoglia" and p["source"].endswith("#" + REVISION) for p in packages):
        raise SystemExit("Cargo did not select the direct convolution revision")
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flash", action="store_true")
    arguments = parser.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as directory:
        os.environ.update(TMPDIR=directory, CARGO_TARGET_DIR=str(SCRATCH / "direct-target"))
        subprocess.run(
            ["cargo", "run" if arguments.flash else "build", "--release", "--locked", "-p", "benchmark"],
            cwd=prepare(Path(directory), emulation=False),
            check=True,
        )
