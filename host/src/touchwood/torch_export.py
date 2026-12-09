"""Export the trained encoders and head as separate int8 TFLite models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .export import TFLiteModel, ops
from .torch_cnn import Inputs, TouchwoodCNN, TrainingResult, tensor_inputs


def _export_part(part: nn.Module, samples: np.ndarray) -> bytes:
    import litert_torch
    from ai_edge_litert.interpreter import Interpreter
    from ai_edge_quantizer import calibrator, quantizer, recipe, recipe_manager
    from ai_edge_quantizer.utils import qsv_utils

    with torch.no_grad():
        sample = torch.from_numpy(samples[:1])
        float_model = litert_torch.convert(part, (sample,)).model_content()
    ((signature, details),) = Interpreter(model_content=float_model).get_signature_list().items()
    (input_name,) = details["inputs"]
    converter = quantizer.Quantizer(float_model)
    quantisation = recipe.static_wi8_ai8()
    converter.load_quantization_recipe(quantisation)
    manager = recipe_manager.RecipeManager()
    manager.load_quantization_recipe(quantisation)
    calibration = {signature: [{input_name: samples[index : index + 1]} for index in range(len(samples))]}
    # Keep the full calibration range. The default moving average clips rare values.
    ranges = calibrator.Calibrator(float_model, num_threads=1, qsv_update_func=qsv_utils.min_max_update)
    ranges.calibrate(calibration, manager)
    buffer = converter.quantize(ranges.get_model_qsvs(), enable_progress_report=False).quantized_model
    if buffer is None:
        raise ValueError("the quantiser returned an empty export")
    converted = bytes(buffer)
    interpreter = Interpreter(model_content=converted)
    for tensor in interpreter.get_input_details() + interpreter.get_output_details():
        if tensor["dtype"] != np.int8 or tensor["shape"][0] != 1:
            raise ValueError("the firmware requires static batch-one int8 inputs and outputs")
    if any(np.issubdtype(tensor["dtype"], np.floating) for tensor in interpreter.get_tensor_details()):
        raise ValueError("the export contains floating-point tensors")
    return converted


def _encoder_samples(model: TouchwoodCNN, inputs: Inputs, sensor: str) -> np.ndarray:
    return np.concatenate([inputs[f"{sensor}_{board}"] for board in model.boards])


def _fused_inputs(model: TouchwoodCNN, inputs: Inputs, encoders: dict[str, TFLiteModel]) -> np.ndarray:
    parts = []
    for sensor, board in model.branches:
        parts.append(encoders[f"{sensor}_encoder"](inputs[f"{sensor}_{board}"]))
        if sensor == "audio":
            parts.append(inputs[f"loge_{board}"])
    parts.extend(inputs[name] for name in model.extra_inputs)
    return np.concatenate(parts, axis=1)


def export_int8(model: TouchwoodCNN, calibration: Inputs) -> dict[str, bytes]:
    """Quantise a static batch of one with the firmware input order.

    Calibration uses prepared fit taps. The head sees the quantised encoder outputs, as it
    does in the firmware.
    """
    from ai_edge_litert.interpreter import Interpreter

    if not calibration or not len(next(iter(calibration.values()))):
        raise ValueError("the export requires representative taps")
    model.eval()
    encoded = {
        f"{sensor}_encoder": _export_part(part, _encoder_samples(model, calibration, sensor))
        for sensor, part in model.encoders.items()
    }
    encoders = {name: TFLiteModel(buffer, interpreter_factory=Interpreter) for name, buffer in encoded.items()}
    head = nn.Sequential(model.head, nn.Softmax(dim=-1)).eval()
    encoded["head"] = _export_part(head, _fused_inputs(model, calibration, encoders))
    return encoded


def predict_int8(model: TouchwoodCNN, parts: dict[str, bytes], inputs: Inputs) -> np.ndarray:
    """Return class probabilities from the split export."""
    from ai_edge_litert.interpreter import Interpreter

    encoders = {
        name: TFLiteModel(buffer, interpreter_factory=Interpreter) for name, buffer in parts.items() if name != "head"
    }
    head = TFLiteModel(parts["head"], interpreter_factory=Interpreter)
    return head(_fused_inputs(model, inputs, encoders))


def save_export_inputs(
    result: TrainingResult, inputs: Inputs, fit_rows: np.ndarray, test_rows: np.ndarray, directory: Path
) -> None:
    """Save a trained fit and its calibration and test taps for export in a separate environment."""
    from . import model as reference
    from .export import to_int8_tflite

    model = result.model.eval()
    calibration = {key: values[fit_rows] for key, values in inputs.items()}
    test = {key: values[test_rows] for key, values in inputs.items()}
    with torch.inference_mode():
        head_samples, _ = model.fuse(tensor_inputs(calibration))
    reference_builders = {"audio": reference.build_audio_encoder, "imu": reference.build_imu_encoder}
    reference_operators = {}
    for sensor in model.encoders:
        builder = reference_builders[sensor]
        part = builder(width=model.width)
        fixed = reference.for_export(part, builder, width=model.width)
        reference_operators[f"{sensor}_encoder"] = sorted(
            ops(to_int8_tflite(fixed, _encoder_samples(model, calibration, sensor)))
        )
    head = reference.build_head(model.head[1].in_features, model.head[-1].out_features)
    fixed = reference.for_export(
        head, reference.build_head, in_dim=model.head[1].in_features, n_classes=model.head[-1].out_features
    )
    reference_operators["head"] = sorted(ops(to_int8_tflite(fixed, head_samples.numpy())))

    directory.mkdir(parents=True, exist_ok=True)
    construction = {
        "boards": model.boards,
        "sensors": model.sensors,
        "n_classes": model.head[-1].out_features,
        "width": model.width,
        "n_time": inputs["time"].shape[1] if "time" in inputs else 0,
        "n_handcrafted": inputs["handcrafted"].shape[1] if "handcrafted" in inputs else 0,
    }
    torch.save(
        {"construction": construction, "weights": model.state_dict(), "class_to_zone": result.class_to_zone},
        directory / "fit.pt",
    )
    np.savez(directory / "calibration.npz", **calibration)
    np.savez(directory / "test.npz", **test)
    (directory / "keras-operators.json").write_text(json.dumps(reference_operators, indent=2) + "\n")


def export_saved_fit(directory: Path, output: Path) -> dict:
    """Write the three parts and compare zone predictions on the saved test taps."""
    from ai_edge_litert.interpreter import Interpreter

    torch.set_num_threads(1)
    fit = torch.load(directory / "fit.pt", weights_only=True, map_location="cpu")
    model = TouchwoodCNN(**fit["construction"]).eval()
    model.load_state_dict(fit["weights"])
    with np.load(directory / "calibration.npz") as calibration:
        parts = export_int8(model, dict(calibration))
    with np.load(directory / "test.npz") as test:
        inputs = dict(test)
    class_to_zone = fit["class_to_zone"]
    with torch.inference_mode():
        float_scores = model(tensor_inputs(inputs))["zone"].softmax(dim=1) @ class_to_zone
    int8_scores = predict_int8(model, parts, inputs) @ class_to_zone.numpy()
    agreements = int((int8_scores.argmax(axis=1) == float_scores.argmax(dim=1).numpy()).sum())
    output.mkdir(parents=True, exist_ok=True)
    for name, content in parts.items():
        (output / f"{name}.tflite").write_bytes(content)
    return {
        "agreeing_taps": agreements,
        "test_taps": len(int8_scores),
        "int8_agreement": agreements / len(int8_scores),
        "torch_operators": {
            name: sorted(ops(content, interpreter_factory=Interpreter)) for name, content in parts.items()
        },
        "keras_operators": json.loads((directory / "keras-operators.json").read_text()),
    }
