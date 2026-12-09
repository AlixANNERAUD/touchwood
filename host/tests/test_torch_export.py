"""Check the split integer export against float inference."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("litert_torch")

from ai_edge_litert.interpreter import Interpreter
from test_torch_cnn import window_inputs

from touchwood.export import ops
from touchwood.torch_cnn import TouchwoodCNN, tensor_inputs
from touchwood.torch_export import export_int8, predict_int8


def test_split_int8_round_trip():
    torch.set_num_threads(1)
    torch.manual_seed(46)
    model = TouchwoodCNN(("A", "B"), "both", 3, width=0.25, n_time=1, n_handcrafted=7).eval()
    inputs = window_inputs(model.boards, "both", taps=12, time=True, handcrafted=True)
    with torch.inference_mode():
        tensors = tensor_inputs(inputs)
        float_scores = model(tensors)["zone"].softmax(dim=1).numpy()

    parts = export_int8(model, inputs)
    assert set(parts) == {"audio_encoder", "imu_encoder", "head"}
    expected_shapes = {"audio_encoder": (1, 1, 800, 1), "imu_encoder": (1, 1, 100, 6), "head": (1, 106)}
    for name, content in parts.items():
        converted = Interpreter(model_content=content)
        (input_detail,) = converted.get_input_details()
        (output_detail,) = converted.get_output_details()
        assert input_detail["dtype"] == output_detail["dtype"] == np.int8
        assert tuple(input_detail["shape"]) == expected_shapes[name]
        assert output_detail["shape"][0] == 1
        assert "TRANSPOSE" not in ops(content, interpreter_factory=Interpreter)
    scores = predict_int8(model, parts, inputs)
    np.testing.assert_allclose(scores, float_scores, atol=0.025)
    np.testing.assert_array_equal(scores.argmax(axis=1), float_scores.argmax(axis=1))
