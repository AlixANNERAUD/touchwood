"""Check the model and the training split on small arrays."""

from itertools import combinations, product

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from touchwood.torch_cnn import TouchwoodCNN, cnn_fit_predict, fit_cnn, tensor_inputs


def window_inputs(boards, sensors, taps=2, *, time=False, handcrafted=False):
    rng = np.random.default_rng(42)
    inputs = {}
    for board in boards:
        if sensors != "imu":
            inputs[f"audio_{board}"] = rng.normal(size=(taps, 1, 800, 1)).astype(np.float32)
            inputs[f"loge_{board}"] = rng.normal(size=(taps, 1)).astype(np.float32)
        if sensors != "microphone":
            inputs[f"imu_{board}"] = rng.normal(size=(taps, 1, 100, 6)).astype(np.float32)
    if time:
        inputs["time"] = rng.normal(size=(taps, len(boards) - 1)).astype(np.float32)
    if handcrafted:
        inputs["handcrafted"] = rng.normal(size=(taps, 7)).astype(np.float32)
    return inputs


BOARD_SUBSETS = [boards for size in range(1, 5) for boards in combinations("ABCD", size)]


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


@pytest.mark.parametrize(("boards", "sensors"), product(BOARD_SUBSETS, ("microphone", "imu", "both")))
def test_input_shapes(boards, sensors):
    inputs = window_inputs(boards, sensors, time=len(boards) > 1, handcrafted=len(boards) % 2 == 0)
    model = TouchwoodCNN(
        boards,
        sensors,
        4,
        width=0.5,
        n_time=inputs["time"].shape[1] if "time" in inputs else 0,
        n_handcrafted=inputs["handcrafted"].shape[1] if "handcrafted" in inputs else 0,
    )
    outputs = model(tensor_inputs(inputs))
    branches = [f"aux_{key}" for key in inputs if key.startswith(("audio_", "imu_"))]
    assert set(outputs) == {"zone", *(branches if len(branches) > 1 else [])}
    assert all(value.shape == (2, 4) for value in outputs.values())


def test_encoders_are_shared_and_head_features_keep_board_order():
    boards = ("C", "A")
    inputs = tensor_inputs(window_inputs(boards, "both", time=True, handcrafted=True))
    model = TouchwoodCNN(boards, "both", 3, n_time=1, n_handcrafted=7).eval()
    visited = []
    hooks = [
        encoder.register_forward_hook(lambda module, _, output: visited.append(module))
        for encoder in model.encoders.values()
    ]
    features, branches = model.fuse(inputs)
    assert visited == [model.encoders[sensor] for sensor in ("audio", "imu", "audio", "imu")]
    assert list(branches) == ["audio_C", "imu_C", "audio_A", "imu_A"]
    torch.testing.assert_close(branches["audio_C"][:, -1:], inputs["loge_C"])
    torch.testing.assert_close(features[:, -8:], torch.cat((inputs["time"], inputs["handcrafted"]), dim=1))
    for hook in hooks:
        hook.remove()


def test_branch_dropout_zeroes_the_embedding_and_log_energy():
    inputs = tensor_inputs(window_inputs(("A",), "both"))
    model = TouchwoodCNN(("A",), "both", 3, branch_dropout=1.0)
    assert torch.count_nonzero(model.fuse(inputs)[0]) == 0
    assert torch.count_nonzero(model.eval().fuse(inputs)[0]) > 0


@pytest.fixture
def training_data():
    inputs = window_inputs(("A",), "imu", taps=12)
    fit = np.arange(8)
    validation = np.arange(8, 10)
    test = np.arange(10, 12)
    targets = np.tile([-8, 10, 41, 90], 2)
    options = {"boards": ("A",), "sensors": "imu", "seed": 7, "learning_rate": 0.003, "width": 0.5}
    return inputs, fit, validation, test, targets, options


def test_point_scores_sum_into_zones(training_data):
    inputs, fit, validation, test, targets, options = training_data
    mapping = {-8: 2, 10: 0, 41: 2, 90: 0}
    result = fit_cnn(inputs, fit, validation, targets, np.array([0, 2]), mapping, epochs=1, **options)
    with torch.inference_mode():
        classes = result.model(tensor_inputs({key: value[test] for key, value in inputs.items()}))
        probabilities = classes["zone"].softmax(dim=1).numpy()
    expected = np.stack(
        (probabilities[:, 1] + probabilities[:, 3], np.zeros(2), probabilities[:, 0] + probabilities[:, 2]), axis=1
    )
    np.testing.assert_allclose(result.predict(inputs, test), expected)
    scores = cnn_fit_predict(
        inputs, fit, validation, test, targets, np.array([0, 2]), result.class_to_zone.numpy(), epochs=1, **options
    )
    np.testing.assert_array_equal(scores, result.predict(inputs, test))


def test_restore_best_weights_and_augment_fit_rows_only(training_data):
    inputs, fit, validation, test, targets, options = training_data
    augmented = []

    def augment(rows, rng):
        augmented.extend(rows)
        return {
            key: value[rows] + rng.normal(size=value[rows].shape).astype(np.float32) * 0.1
            for key, value in inputs.items()
        }

    mapping = np.array([0, 1, 0, 1])
    validation_zones = np.full(len(validation), 2)
    first = fit_cnn(
        inputs, fit, validation, targets, validation_zones, mapping, n_zones=3, epochs=1, augment=augment, **options
    )
    augmented.clear()
    stopped = fit_cnn(
        inputs,
        fit,
        validation,
        targets,
        validation_zones,
        mapping,
        n_zones=3,
        epochs=6,
        patience=2,
        augment=augment,
        **options,
    )
    assert stopped.epochs == 3
    assert stopped.best_epoch == 1
    assert stopped.validation_accuracy == 0
    np.testing.assert_array_equal(sorted(augmented), sorted(np.tile(fit, 3)))
    for name, value in first.model.state_dict().items():
        torch.testing.assert_close(stopped.model.state_dict()[name], value, atol=0, rtol=0)
    np.testing.assert_array_equal(stopped.predict(inputs, test), first.predict(inputs, test))
