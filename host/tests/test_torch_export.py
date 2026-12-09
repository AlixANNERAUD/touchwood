"""Check the split integer export against float inference."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("litert_torch")

from ai_edge_litert.interpreter import Interpreter
from test_torch_cnn import window_inputs

from touchwood import export, torch_export
from touchwood.torch_cnn import TouchwoodCNN, tensor_inputs


@pytest.mark.parametrize(
    ("boards", "sensors", "head_width"),
    [(("A", "B"), "both", 106), (("A",), "microphone", 33), (("A",), "imu", 16)],
)
def test_split_int8_round_trip(boards, sensors, head_width):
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
    scores = torch_export.predict_int8(model, parts, inputs)
    np.testing.assert_allclose(scores, float_scores, atol=0.025)
    # Quantisation can change the order of nearly tied scores.
    ordered = np.sort(float_scores, axis=1)
    decisive = ordered[:, -1] - ordered[:, -2] > 0.02
    # The untrained models give nearly flat scores, so few taps have a clear winner. The score check
    # above covers every tap; this check needs at least two decisive taps to mean something.
    assert decisive.sum() >= 2, f"only {decisive.sum()} of {len(decisive)} taps have a clear winner"
    np.testing.assert_array_equal(scores[decisive].argmax(axis=1), float_scores[decisive].argmax(axis=1))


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
