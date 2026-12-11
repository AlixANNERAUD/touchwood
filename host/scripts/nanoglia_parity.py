"""Compare the nanoglia runtime with LiteRT on an exported int8 fit, part by part.

Run from `host/` in the export environment (the same one as `scripts/export_torch_cnn.py`):

```sh
PYTHONPATH=src uv run --project firmware-export --group export python scripts/nanoglia_parity.py \
    "$fit" "$export"
```

The fit directory holds `fit.pt`, `calibration.npz` and `test.npz` (saved by
`scripts/cnn_parity.py --export-directory`). The export directory holds the `<part>.tflite`
files written by `scripts/export_torch_cnn.py`. For each part, the script quantises the saved
test taps exactly as `touchwood.torch_export.predict_int8` does, writes the raw int8 input
tensors to the work directory, runs the `host/nanoglia-check` binary on them and compares the
raw int8 outputs with LiteRT. It then compares the final zone predictions of nanoglia with
LiteRT and with the float model. The report goes to stdout as JSON.

The LiteRT reference runs the builtin kernels without the XNNPACK delegate. The builtin
convolutions requantise with two roundings, like TensorFlow Lite Micro and like the CMSIS-NN
kernels of the firmware. The XNNPACK delegate, which the Python interpreter applies by default,
requantises with one rounding. Its convolution and fully connected outputs differ by one int8
step on some values, and later layers can amplify this difference. The report gives the zone
agreement with this default interpreter in the `*_xnnpack` keys as a diagnostic.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

HOST = Path(__file__).resolve().parents[1]
NANOGLIA_CHECK = HOST / "nanoglia-check"


def resolve_binary(path: Path | None) -> Path:
    """Return the nanoglia-check binary, building it with cargo when it is missing."""
    if path is not None:
        if not path.exists():
            raise FileNotFoundError(f"no nanoglia-check binary at {path}")
        return path
    target_directory = os.environ.get("CARGO_TARGET_DIR")
    base = Path(target_directory) if target_directory else NANOGLIA_CHECK / "target"
    binary = base / "release" / "nanoglia-check"
    if not binary.exists():
        if shutil.which("cargo") is None:
            raise RuntimeError("cargo is not on PATH: build host/nanoglia-check or pass --binary")
        subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(NANOGLIA_CHECK / "Cargo.toml")], check=True
        )
    if not binary.exists():
        raise FileNotFoundError(f"cargo did not produce {binary}")
    return binary


def run_nanoglia(binary: Path, model: Path, input_file: Path, output_file: Path) -> dict:
    """Run one part on a raw input file and return the JSON line the binary prints."""
    result = subprocess.run(
        [str(binary), str(model), str(input_file), str(output_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout.splitlines()[0])


class FixedEncoder:
    """Stand-in for a TFLiteModel that returns fixed dequantised outputs per input array."""

    def __init__(self, outputs_by_input: dict[int, np.ndarray]):
        self.outputs_by_input = outputs_by_input

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.outputs_by_input[id(x)]


def load_fit(fit_directory: Path):
    """Load the saved model and its class-to-zone matrix, as `export_saved_fit` does."""
    import torch

    from touchwood.torch_cnn import TouchwoodCNN

    fit = torch.load(fit_directory / "fit.pt", weights_only=True, map_location="cpu")
    model = TouchwoodCNN(**fit["construction"]).eval()
    model.load_state_dict(fit["weights"])
    return model, fit["class_to_zone"]


def part_input_rows(model, inputs: dict, parts: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Return the int8 input rows of each part and its LiteRT models, in the order `predict_int8` feeds it."""
    from touchwood import torch_export
    from touchwood.export import TFLiteModel

    models = {
        name: TFLiteModel(content, interpreter_factory=torch_export.builtin_interpreter)
        for name, content in parts.items()
    }
    rows = {}
    for sensor in model.encoders:
        name = f"{sensor}_encoder"
        rows[name] = models[name].quantize(torch_export._encoder_samples(model, inputs, sensor))
    fused = torch_export._fused_inputs(model, inputs, models)
    rows["head"] = models["head"].quantize(fused)
    return rows, models


def litert_outputs(model_part, rows: np.ndarray) -> np.ndarray:
    """Run LiteRT on the quantised rows and return the raw output tensors."""
    return np.stack([model_part.run(row[None]) for row in rows])


def xnnpack_predict(model, parts: dict[str, bytes], inputs: dict) -> np.ndarray:
    """Return predictions from the default LiteRT interpreter with XNNPACK."""
    from ai_edge_litert.interpreter import Interpreter

    from touchwood import torch_export
    from touchwood.export import TFLiteModel

    models = {name: TFLiteModel(content, interpreter_factory=Interpreter) for name, content in parts.items()}
    encoders = {name: model for name, model in models.items() if name != "head"}
    fused = torch_export._fused_inputs(model, inputs, encoders)
    return models["head"](fused)


def compare_arrays(litert: np.ndarray, nanoglia: np.ndarray) -> dict:
    """Count the exact matches and the maximum absolute difference in int8 steps."""
    difference = np.abs(litert.astype(np.int16) - nanoglia.astype(np.int16))
    return {
        "exact": int((difference == 0).sum()),
        "total": int(difference.size),
        "max_abs_diff": int(difference.max()) if difference.size else 0,
        "differing_rows": int((difference > 0).any(axis=tuple(range(1, difference.ndim))).sum()),
    }


def nanoglia_fused(model, inputs: dict, encoder_outputs: dict[str, np.ndarray]) -> np.ndarray:
    """Fuse the dequantised nanoglia encoder outputs like `_fused_inputs` does for LiteRT."""
    from touchwood import torch_export

    taps = len(next(iter(inputs.values())))
    encoders = {}
    for sensor in model.encoders:
        name = f"{sensor}_encoder"
        block = encoder_outputs[name]
        outputs = {
            id(inputs[f"{sensor}_{board}"]): block[index * taps : (index + 1) * taps]
            for index, board in enumerate(model.boards)
        }
        encoders[name] = FixedEncoder(outputs)
    return torch_export._fused_inputs(model, inputs, encoders)


def compare(fit_directory: Path, export_directory: Path, work: Path, binary: Path, limit: int | None = None) -> dict:
    """Run every part with nanoglia and LiteRT and compare the outputs and the zone predictions."""
    import torch

    from touchwood.torch_cnn import tensor_inputs

    torch.set_num_threads(1)
    model, class_to_zone = load_fit(fit_directory)
    with np.load(fit_directory / "test.npz") as test:
        inputs = dict(test)
    if limit is not None:
        inputs = {name: values[:limit] for name, values in inputs.items()}
    parts = {path.stem: path.read_bytes() for path in sorted(export_directory.glob("*.tflite"))}
    if "head" not in parts:
        raise ValueError(f"no head.tflite in {export_directory}")
    rows, models = part_input_rows(model, inputs, parts)
    work.mkdir(parents=True, exist_ok=True)

    taps = len(next(iter(inputs.values())))
    report: dict = {"fit": str(fit_directory), "export": str(export_directory), "test_taps": taps, "parts": {}}
    nanoglia_outputs = {}
    litert_part_outputs = {}
    for name, content in parts.items():
        input_file = work / f"{name}.input.bin"
        output_file = work / f"{name}.nanoglia.bin"
        litert_file = work / f"{name}.litert.bin"
        rows[name].tofile(input_file)
        info = run_nanoglia(binary, export_directory / f"{name}.tflite", input_file, output_file)
        nanoglia = np.fromfile(output_file, dtype=np.int8).reshape(info["runs"], info["output_bytes"])
        litert = litert_outputs(models[name], rows[name])
        litert.tofile(litert_file)
        nanoglia_outputs[name] = nanoglia
        litert_part_outputs[name] = litert
        report["parts"][name] = {
            "tflite_bytes": len(content),
            "graph_bytes": info["graph_bytes"],
            "context_bytes": info["context_bytes"],
            "arena_bytes": info["arena_bytes"],
            "input_bytes": info["input_bytes"],
            "output_bytes": info["output_bytes"],
            "runs": info["runs"],
            "kernels": info["operators"],
            **compare_arrays(litert, nanoglia),
        }

    with torch.inference_mode():
        float_scores = model(tensor_inputs(inputs))["zone"].softmax(dim=1) @ class_to_zone
    litert_scores = models["head"].dequantize(litert_part_outputs["head"]) @ class_to_zone.numpy()
    encoder_outputs = {
        f"{sensor}_encoder": models[f"{sensor}_encoder"].dequantize(nanoglia_outputs[f"{sensor}_encoder"])
        for sensor in model.encoders
    }
    fused_nanoglia = nanoglia_fused(model, inputs, encoder_outputs)
    head_nanoglia_input = models["head"].quantize(fused_nanoglia)
    head_input_file = work / "head.nanoglia-input.bin"
    head_output_file = work / "head.nanoglia-pipeline.bin"
    head_nanoglia_input.tofile(head_input_file)
    run_nanoglia(binary, export_directory / "head.tflite", head_input_file, head_output_file)
    head_nanoglia = np.fromfile(head_output_file, dtype=np.int8).reshape(taps, report["parts"]["head"]["output_bytes"])
    nanoglia_scores = models["head"].dequantize(head_nanoglia) @ class_to_zone.numpy()

    # The default interpreter, with the XNNPACK delegate, is a diagnostic reference only.
    xnnpack_scores = xnnpack_predict(model, parts, inputs) @ class_to_zone.numpy()

    float_zones = float_scores.argmax(dim=1).numpy()
    nanoglia_zones = nanoglia_scores.argmax(axis=1)
    litert_zones = litert_scores.argmax(axis=1)
    xnnpack_zones = xnnpack_scores.argmax(axis=1)
    zones = {
        "nanoglia_vs_litert": int((nanoglia_zones == litert_zones).sum()),
        "nanoglia_vs_float": int((nanoglia_zones == float_zones).sum()),
        "litert_vs_float": int((litert_zones == float_zones).sum()),
        "nanoglia_vs_litert_xnnpack": int((nanoglia_zones == xnnpack_zones).sum()),
        "litert_xnnpack_vs_float": int((xnnpack_zones == float_zones).sum()),
        "test_taps": taps,
    }
    report["zones"] = zones
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_directory", type=Path, help="fit saved by cnn_parity.py (fit.pt, test.npz)")
    parser.add_argument("export_directory", type=Path, help="directory of the <part>.tflite files")
    parser.add_argument("--work", type=Path, default=None, help="directory for the raw input and output files")
    parser.add_argument("--binary", type=Path, default=None, help="path of the nanoglia-check binary")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N test taps")
    arguments = parser.parse_args()
    if arguments.limit is not None and arguments.limit < 1:
        parser.error("the tap limit must be positive")
    binary = resolve_binary(arguments.binary)
    work = arguments.work if arguments.work is not None else arguments.export_directory / "nanoglia-work"
    report = compare(arguments.fit_directory, arguments.export_directory, work, binary, arguments.limit)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
