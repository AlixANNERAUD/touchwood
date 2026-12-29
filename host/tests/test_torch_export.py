"""Check the split integer export against float inference."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("litert_torch")

from ai_edge_litert.interpreter import Interpreter
from test_torch_cnn import window_inputs

from touchwood import export, torch_export
from touchwood.torch_cnn import TouchwoodCNN, TrainingResult, tensor_inputs


@pytest.mark.parametrize(
    ("boards", "sensors", "head_width"),
    [(("A", "B"), "both", 106), (("A",), "microphone", 33), (("A",), "imu", 16)],
)
def test_split_int8_round_trip(boards, sensors, head_width, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(46)
    with_extras = len(boards) > 1
    model = TouchwoodCNN(boards, sensors, 3, width=0.25, n_time=int(with_extras), n_handcrafted=7 * with_extras).eval()
    inputs = window_inputs(boards, sensors, taps=12, time=with_extras, handcrafted=with_extras)
    with torch.inference_mode():
        tensors = tensor_inputs(inputs)
        float_scores = model(tensors)["zone"].softmax(dim=1).numpy()

    parts = torch_export.export_int8(model, inputs)
    expected_shapes = {"head": (1, head_width)}
    if sensors != "imu":
        expected_shapes["audio_encoder"] = (1, 1, 800, 1)
    if sensors != "microphone":
        expected_shapes["imu_encoder"] = (1, 1, 100, 6)
    assert set(parts) == set(expected_shapes)
    for name, content in parts.items():
        converted = Interpreter(model_content=content)
        (input_detail,) = converted.get_input_details()
        (output_detail,) = converted.get_output_details()
        assert input_detail["dtype"] == output_detail["dtype"] == np.int8
        assert tuple(input_detail["shape"]) == expected_shapes[name]
        assert output_detail["shape"][0] == 1
        assert "TRANSPOSE" not in export.check_nanoglia(content, interpreter_factory=Interpreter)
    created = []
    real_builtin_interpreter = torch_export.builtin_interpreter

    def recording_builtin_interpreter(*, model_content):
        interpreter = real_builtin_interpreter(model_content)
        created.append(interpreter)
        return interpreter

    monkeypatch.setattr(torch_export, "builtin_interpreter", recording_builtin_interpreter)
    scores = torch_export.predict_int8(model, parts, inputs)
    assert len(created) == len(parts)
    assert all(op["op_name"] != "DELEGATE" for interpreter in created for op in interpreter._get_ops_details())
    np.testing.assert_allclose(scores, float_scores, atol=0.025)
    # Quantisation can change the order of nearly tied scores.
    ordered = np.sort(float_scores, axis=1)
    decisive = ordered[:, -1] - ordered[:, -2] > 0.02
    # The untrained models give nearly flat scores, so few taps have a clear winner. The score check
    # above covers every tap; this check needs at least two decisive taps to mean something.
    assert decisive.sum() >= 2, f"only {decisive.sum()} of {len(decisive)} taps have a clear winner"
    np.testing.assert_array_equal(scores[decisive].argmax(axis=1), float_scores[decisive].argmax(axis=1))


def test_the_export_keeps_the_output_of_an_empty_channel():
    torch.set_num_threads(1)
    torch.manual_seed(46)
    model = TouchwoodCNN(("A",), "imu", 3, width=0.25).eval()
    with torch.no_grad():
        # Without weights, the first hidden unit of the head gives a constant from its bias.
        model.head[1].weight[0] = 0
        model.head[1].bias[0] = 2.0
        # The scores then depend on this constant more than on the other units.
        model.head[3].weight *= 0.01
        model.head[3].weight[:, 0] = torch.tensor([1.0, -1.0, 0.0])
    # An untrained encoder has a very small output. Larger windows give the head a realistic input scale.
    inputs = {name: 50 * values for name, values in window_inputs(("A",), "imu", taps=12).items()}
    with torch.inference_mode():
        expected = model(tensor_inputs(inputs))["zone"].softmax(dim=1).numpy()
    scores = torch_export.predict_int8(model, torch_export.export_int8(model, inputs), inputs)
    np.testing.assert_allclose(scores, expected, atol=0.04)
    assert (model.head[1].weight[0] == 0).all()


def test_calibration_subset_is_deterministic_and_keeps_inputs_aligned():
    calibration = {"one": np.arange(600), "two": np.arange(600) + 10}
    subset = torch_export._calibration_subset(calibration, 500)
    repeated = torch_export._calibration_subset(calibration, 500)
    assert len(np.unique(subset["one"])) == 500
    np.testing.assert_array_equal(subset["one"], repeated["one"])
    np.testing.assert_array_equal(subset["two"], subset["one"] + 10)
    with pytest.raises(ValueError, match="must be positive"):
        torch_export._calibration_subset(calibration, 0)


def test_saved_export_rejects_unsupported_operators_before_writing(tmp_path, monkeypatch):
    construction = {"boards": ("A",), "sensors": "imu", "n_classes": 3}
    model = TouchwoodCNN(**construction)
    torch.save({"construction": construction, "weights": model.state_dict()}, tmp_path / "fit.pt")
    np.savez(tmp_path / "calibration.npz", imu_A=np.zeros((1, 1, 100, 6), dtype=np.float32))
    monkeypatch.setattr(torch_export, "export_int8", lambda *args, **kwargs: {"imu_encoder": b"model"})
    monkeypatch.setattr(export, "ops", lambda *args, **kwargs: {"CUSTOM"})
    output = tmp_path / "export"
    with pytest.raises(ValueError, match="operators not supported by nanoglia.*CUSTOM"):
        torch_export.export_saved_fit(tmp_path, output)
    assert not output.exists()


def test_sweep_fits_give_int8_test_scores(tmp_path):
    path = Path(__file__).parents[1] / "scripts" / "export_sweep_fits.py"
    spec = importlib.util.spec_from_file_location("export_sweep_fits", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    torch.set_num_threads(1)
    torch.manual_seed(46)
    model = TouchwoodCNN(("A",), "microphone", 3, width=0.25).eval()
    inputs = window_inputs(("A",), "microphone", taps=12, time=False, handcrafted=False)
    rows = np.arange(12)
    fit = TrainingResult(model, torch.eye(3), 1, 1, 0.0)
    directory = tmp_path / "fits" / "A-microphone-notime-4x2-cnn" / "seed0-fold0"
    torch_export.save_export_inputs(fit, inputs, rows, rows[:4], directory, reference_operators=False)
    scores = fit.predict(inputs, rows[:4])
    taps = {
        "score_kind": "probability",
        "n_zones": 3,
        "session": ["s"] * 4,
        "take_label": ["p"] * 4,
        "take_stamp": ["0"] * 4,
        "tap": [0, 1, 2, 3],
        "point": ["p00_00"] * 4,
        "tap_pair": [0, 0, 1, 1],
        "zone": [0, 0, 1, 1],
        "scores": np.round(scores, 4).tolist(),
    }
    result = {"unit": "A-microphone-notime-4x2-cnn/seed0-fold0", "accuracy": 0.5, "test_scores": taps}
    (directory / script.SAVED_RESULT).write_text(json.dumps(result))

    # Run in this process: a worker process cannot import a script that is loaded from its path.
    output = tmp_path / "int8" / "seed0-fold0.json"
    quantised = script.export_fit(directory, output, 500)
    assert json.loads(output.read_text()) == quantised
    assert set(quantised["test_scores"]) == set(taps)
    np.testing.assert_allclose(quantised["test_scores"]["scores"], scores, atol=0.03)
    assert set(quantised["tflite_bytes"]) == {"audio_encoder", "head"}
    assert quantised["float_accuracy"] == 0.5 and 0 <= quantised["double_tap_accuracy"] <= 1
