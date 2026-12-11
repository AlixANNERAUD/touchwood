"""Check the nanoglia parity script on a tiny untrained export, without the cluster."""

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("litert_torch")

from test_torch_cnn import window_inputs

from touchwood import torch_export
from touchwood.torch_cnn import TouchwoodCNN

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
NANOGLIA_CHECK = Path(__file__).resolve().parents[1] / "nanoglia-check"


def load_script(name):
    specification = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def parity():
    return load_script("nanoglia_parity")


@pytest.fixture(scope="module")
def tiny_export(tmp_path_factory):
    """Export a tiny untrained model and save its fit, like the sweep does."""
    torch.set_num_threads(1)
    torch.manual_seed(46)
    model = TouchwoodCNN(("A", "B"), "both", 3, width=0.25, n_time=1, n_handcrafted=7).eval()
    inputs = window_inputs(("A", "B"), "both", taps=12, time=True, handcrafted=True)
    parts = torch_export.export_int8(model, inputs)
    directory = tmp_path_factory.mktemp("tiny")
    export_directory = directory / "export"
    export_directory.mkdir()
    for name, content in parts.items():
        (export_directory / f"{name}.tflite").write_bytes(content)
    fit_directory = directory / "fit"
    fit_directory.mkdir()
    construction = {
        "boards": ("A", "B"),
        "sensors": "both",
        "n_classes": 3,
        "width": 0.25,
        "n_time": 1,
        "n_handcrafted": 7,
    }
    torch.save(
        {"construction": construction, "weights": model.state_dict(), "class_to_zone": torch.eye(3)},
        fit_directory / "fit.pt",
    )
    np.savez(fit_directory / "calibration.npz", **inputs)
    np.savez(fit_directory / "test.npz", **inputs)
    return fit_directory, export_directory


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo is not installed")
def test_nanoglia_matches_litert_on_a_tiny_export(parity, tiny_export, tmp_path):
    fit_directory, export_directory = tiny_export
    target = tmp_path / "cargo-target"
    subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(NANOGLIA_CHECK / "Cargo.toml")],
        check=True,
        env={**os.environ, "CARGO_TARGET_DIR": str(target)},
    )
    binary = target / "release" / "nanoglia-check"
    assert binary.exists()
    report = parity.compare(fit_directory, export_directory, tmp_path / "work", binary)
    assert report["test_taps"] == 12
    assert set(report["parts"]) == {"audio_encoder", "imu_encoder", "head"}
    expected_runs = {"audio_encoder": 24, "imu_encoder": 24, "head": 12}
    for name, part in report["parts"].items():
        assert part["runs"] == expected_runs[name]
        assert 0 <= part["exact"] <= part["total"]
        assert 0 <= part["differing_rows"] <= part["runs"]
        # The reference is LiteRT without the XNNPACK delegate. The convolutions are then bit-exact.
        # The second fully connected layer of the head can differ by one step before the softmax.
        assert part["max_abs_diff"] <= (1 if name == "head" else 0)
        # The arena holds the graph block and one execution context.
        assert part["arena_bytes"] >= part["graph_bytes"] + part["context_bytes"] - 16
        assert part["context_bytes"] > 0
        assert (tmp_path / "work" / f"{name}.input.bin").stat().st_size == part["runs"] * part["input_bytes"]
    zones = report["zones"]
    assert zones["test_taps"] == 12
    keys = (
        "nanoglia_vs_litert",
        "nanoglia_vs_float",
        "litert_vs_float",
        "nanoglia_vs_litert_xnnpack",
        "litert_xnnpack_vs_float",
    )
    for key in keys:
        assert 0 <= zones[key] <= 12


def test_the_litert_reference_runs_without_the_xnnpack_delegate(parity, tiny_export):
    _, export_directory = tiny_export
    interpreter = torch_export.builtin_interpreter((export_directory / "audio_encoder.tflite").read_bytes())
    interpreter.allocate_tensors()
    names = [operator["op_name"] for operator in interpreter._get_ops_details()]
    assert names and "DELEGATE" not in names


def test_compare_arrays_counts_exact_matches(parity):
    litert = np.array([[1, -2, 3], [4, 5, 6]], dtype=np.int8)
    nanoglia = np.array([[1, -2, 4], [4, 5, 6]], dtype=np.int8)
    assert parity.compare_arrays(litert, nanoglia) == {
        "exact": 5,
        "total": 6,
        "max_abs_diff": 1,
        "differing_rows": 1,
    }
