"""Export the trained encoders and head as separate int8 TFLite models."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .export import TFLiteModel, check_nanoglia, ops
from .torch_cnn import Inputs, TouchwoodCNN, TrainingResult, tensor_inputs

# See `fill_empty_channels`.
EMPTY_CHANNEL_WEIGHT = 1e-5


def builtin_interpreter(model_content: bytes):
    """Return a LiteRT interpreter without the default delegates."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    return Interpreter(
        model_content=model_content,
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )


def _float_part(part: nn.Module, samples: np.ndarray) -> bytes:
    import litert_torch

    with torch.no_grad():
        return litert_torch.convert(part, (torch.from_numpy(samples[:1]),)).model_content()


def _export_part(part: nn.Module, samples: np.ndarray) -> bytes:
    from ai_edge_quantizer import calibrator, quantizer, recipe, recipe_manager
    from ai_edge_quantizer.utils import qsv_utils

    float_model = _float_part(part, samples)
    ((signature, details),) = builtin_interpreter(float_model).get_signature_list().items()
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
    interpreter = builtin_interpreter(converted)
    for tensor in interpreter.get_input_details() + interpreter.get_output_details():
        if tensor["dtype"] != np.int8 or tensor["shape"][0] != 1:
            raise ValueError("the firmware requires static batch-one int8 inputs and outputs")
    if any(np.issubdtype(tensor["dtype"], np.floating) for tensor in interpreter.get_tensor_details()):
        raise ValueError("the export contains floating-point tensors")
    return converted


def fill_empty_channels(model: TouchwoodCNN) -> TouchwoodCNN:
    """Return a copy of the model where each output channel has a weight that is not zero.

    Pruning can set all the weights of a channel to zero. The quantiser then gives the channel a weight
    scale near 1e-11. The scale of the bias is the product of the scales of the input and of the weights, so
    the 32-bit bias saturates and the channel loses its constant output. One small weight gives a usable
    scale and has a negligible effect on the output. A model without an empty channel does not change.

    Limit: the largest bias of a filled channel is about 170 times the scale of its input. A larger bias still
    saturates. The rule does not look at the batch normalisation that the converter merges into the layer.
    """
    model = copy.deepcopy(model)
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, nn.Conv2d | nn.Linear):
                empty = layer.weight.abs().flatten(1).amax(dim=1) < EMPTY_CHANNEL_WEIGHT
                first_weight = (empty, *[0] * (layer.weight.ndim - 1))
                layer.weight[first_weight] = EMPTY_CHANNEL_WEIGHT
    return model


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


def _calibration_subset(calibration: Inputs, calibration_taps: int) -> Inputs:
    if calibration_taps < 1:
        raise ValueError("the calibration tap limit must be positive")
    if not calibration:
        raise ValueError("the export requires representative taps")
    count = len(next(iter(calibration.values())))
    if not count or any(len(values) != count for values in calibration.values()):
        raise ValueError("calibration inputs must contain the same nonzero number of taps")
    if count <= calibration_taps:
        return calibration
    rows = np.sort(np.random.default_rng(0).choice(count, size=calibration_taps, replace=False))
    return {name: values[rows] for name, values in calibration.items()}


def export_int8(model: TouchwoodCNN, calibration: Inputs, *, calibration_taps: int = 500) -> dict[str, bytes]:
    """Quantise a static batch of one with the firmware input order.

    Calibration selects up to `calibration_taps` prepared fit taps with a fixed seed.
    The head sees the quantised encoder outputs, as it does in the firmware.
    """
    calibration = _calibration_subset(calibration, calibration_taps)
    model = fill_empty_channels(model).eval()
    encoded = {
        f"{sensor}_encoder": _export_part(part, _encoder_samples(model, calibration, sensor))
        for sensor, part in model.encoders.items()
    }
    encoders = {name: TFLiteModel(buffer, interpreter_factory=builtin_interpreter) for name, buffer in encoded.items()}
    head = nn.Sequential(model.head, nn.Softmax(dim=-1)).eval()
    encoded["head"] = _export_part(head, _fused_inputs(model, calibration, encoders))
    return encoded


def predict_int8(model: TouchwoodCNN, parts: dict[str, bytes], inputs: Inputs) -> np.ndarray:
    """Return class probabilities from the split export."""
    encoders = {
        name: TFLiteModel(buffer, interpreter_factory=builtin_interpreter)
        for name, buffer in parts.items()
        if name != "head"
    }
    head = TFLiteModel(parts["head"], interpreter_factory=builtin_interpreter)
    return head(_fused_inputs(model, inputs, encoders))


def _keras_operators(model: TouchwoodCNN, calibration: Inputs) -> dict[str, list[str]]:
    """The operators of the int8 conversion of the Keras CNN with the same shape. This needs TensorFlow."""
    from . import model as reference
    from .export import to_int8_tflite

    with torch.inference_mode():
        head_samples, _ = model.fuse(tensor_inputs(calibration))
    reference_builders = {"audio": reference.build_audio_encoder, "imu": reference.build_imu_encoder}
    reference_operators = {}
    for sensor in model.encoders:
        builder = reference_builders[sensor]
        part = builder(width=model.width)
        fixed = reference.for_export(part, builder, width=model.width)
        reference_operators[f"{sensor}_encoder"] = sorted(
            ops(
                to_int8_tflite(fixed, _encoder_samples(model, calibration, sensor)),
                interpreter_factory=builtin_interpreter,
            )
        )
    head = reference.build_head(model.head[1].in_features, model.head[-1].out_features)
    fixed = reference.for_export(
        head, reference.build_head, in_dim=model.head[1].in_features, n_classes=model.head[-1].out_features
    )
    reference_operators["head"] = sorted(
        ops(to_int8_tflite(fixed, head_samples.numpy()), interpreter_factory=builtin_interpreter)
    )
    return reference_operators


def save_export_inputs(
    result: TrainingResult,
    inputs: Inputs,
    fit_rows: np.ndarray,
    test_rows: np.ndarray,
    directory: Path,
    *,
    reference_operators: bool = True,
) -> None:
    """Save a trained fit and its calibration and test taps for export in a separate environment.

    The test taps keep the order of `test_rows`. With `reference_operators`, also save the operators
    of the Keras conversion, for the report of `export_saved_fit`.
    """
    model = result.model.eval()
    calibration = {key: values[fit_rows] for key, values in inputs.items()}
    test = {key: values[test_rows] for key, values in inputs.items()}
    operators = _keras_operators(model, calibration) if reference_operators else None

    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"construction": model.construction, "weights": model.state_dict(), "class_to_zone": result.class_to_zone},
        directory / "fit.pt",
    )
    np.savez(directory / "calibration.npz", **calibration)
    np.savez(directory / "test.npz", **test)
    if operators is not None:
        (directory / "keras-operators.json").write_text(json.dumps(operators, indent=2) + "\n")


def quantise_saved_fit(
    directory: Path, *, calibration_taps: int = 500
) -> tuple[dict[str, bytes], dict[str, list[str]], np.ndarray, np.ndarray]:
    """Export a saved fit to int8 and score its saved test taps.

    Returns the split models, their operators, and the float and int8 zone scores of the test taps.
    Calling `torch.set_num_threads` changes the thread count for the whole process.
    """
    torch.set_num_threads(1)
    fit = torch.load(directory / "fit.pt", weights_only=True, map_location="cpu")
    model = TouchwoodCNN(**fit["construction"]).eval()
    model.load_state_dict(fit["weights"])
    with np.load(directory / "calibration.npz") as calibration:
        parts = export_int8(model, dict(calibration), calibration_taps=calibration_taps)
    operators = {
        name: sorted(check_nanoglia(content, interpreter_factory=builtin_interpreter))
        for name, content in parts.items()
    }
    with np.load(directory / "test.npz") as test:
        inputs = dict(test)
    class_to_zone = fit["class_to_zone"]
    with torch.inference_mode():
        float_scores = (model(tensor_inputs(inputs))["zone"].softmax(dim=1) @ class_to_zone).numpy()
    int8_scores = predict_int8(model, parts, inputs) @ class_to_zone.numpy()
    return parts, operators, float_scores, int8_scores


def float_parts_of_saved_fit(directory: Path) -> dict[str, bytes]:
    """Convert a saved fit to float `.tflite` parts, to compare their size with the int8 parts."""
    fit = torch.load(directory / "fit.pt", weights_only=True, map_location="cpu")
    model = TouchwoodCNN(**fit["construction"]).eval()
    model.load_state_dict(fit["weights"])
    with np.load(directory / "calibration.npz") as calibration:
        inputs = {name: values[:1] for name, values in calibration.items()}
    with torch.inference_mode():
        fused = model.fuse(tensor_inputs(inputs))[0].numpy()
    parts = {
        f"{sensor}_encoder": _float_part(part, _encoder_samples(model, inputs, sensor))
        for sensor, part in model.encoders.items()
    }
    parts["head"] = _float_part(nn.Sequential(model.head, nn.Softmax(dim=-1)).eval(), fused)
    return parts


def export_saved_fit(directory: Path, output: Path, *, calibration_taps: int = 500) -> dict:
    """Write the split models and compare zone predictions on the saved test taps."""
    parts, operators, float_scores, int8_scores = quantise_saved_fit(directory, calibration_taps=calibration_taps)
    agreements = int((int8_scores.argmax(axis=1) == float_scores.argmax(axis=1)).sum())
    keras_operators = directory / "keras-operators.json"
    output.mkdir(parents=True, exist_ok=True)
    for name, content in parts.items():
        (output / f"{name}.tflite").write_bytes(content)
    return {
        "agreeing_taps": agreements,
        "test_taps": len(int8_scores),
        "int8_agreement": agreements / len(int8_scores),
        "torch_operators": operators,
        "keras_operators": json.loads(keras_operators.read_text()) if keras_operators.exists() else None,
    }


# The float scores of a reloaded fit differ from the stored ones by rounding and by the PyTorch version only.
SCORE_TOLERANCE = 2e-3


def int8_result(result: dict, float_scores: np.ndarray, int8_scores: np.ndarray) -> dict:
    """The sweep result of a unit with the scores of its int8 export.

    `float_scores` are the scores of the reloaded fit. They must match the scores in `result`: this
    checks that the saved test taps are in the order of the tap identities. The accuracies and the
    confusion matrix come from the int8 scores. All other fields stay. The function refuses a result when
    the test taps give another number of double-tap pairs than the sweep found, because the file would
    then contradict itself.
    """
    taps = result["test_scores"]
    stored = np.asarray(taps["scores"], dtype=float)
    if stored.shape != float_scores.shape or not np.allclose(stored, float_scores, rtol=0, atol=SCORE_TOLERANCE):
        raise ValueError(f"{result['unit']}: the saved fit does not give the stored test scores")
    truth = np.asarray(taps["zone"])
    prediction = int8_scores.argmax(axis=1)
    n_zones = taps["n_zones"]
    confusion = np.zeros((n_zones, n_zones), dtype=int)
    np.add.at(confusion, (truth, prediction), 1)
    recall = np.diag(confusion)[confusion.sum(axis=1) > 0] / confusion.sum(axis=1)[confusion.sum(axis=1) > 0]
    pairs = defaultdict(list)
    identity = zip(taps["session"], taps["take_label"], taps["take_stamp"], taps["tap_pair"], taps["point"])
    for row, key in enumerate(identity):
        if key[3] >= 0:
            pairs[key].append(row)
    pairs = np.asarray([rows for rows in pairs.values() if len(rows) == 2], dtype=int).reshape(-1, 2)
    # The sweep finds the pairs on the whole data set. A key with more taps there can give a pair here.
    if len(pairs) != result.get("n_double_tap_pairs", len(pairs)):
        raise ValueError(f"{result['unit']}: the test taps give another number of double-tap pairs")
    double_tap = {}
    if len(pairs):
        combined = int8_scores[pairs].mean(axis=1).argmax(axis=1)
        double_tap = {
            "double_tap_accuracy": float((combined == truth[pairs[:, 0]]).mean()),
            "single_tap_accuracy_on_pairs": float((prediction[pairs] == truth[pairs]).mean()),
        }
    return {
        **result,
        "quantisation": "int8",
        "float_accuracy": result["accuracy"],
        "accuracy": float((prediction == truth).mean()),
        "balanced_accuracy": float(recall.mean()),
        "confusion_matrix": confusion.tolist(),
        **double_tap,
        "test_scores": {**taps, "score_kind": "probability", "scores": np.round(int8_scores, 4).tolist()},
    }
