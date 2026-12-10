"""Check the model and the training split on small arrays."""

from itertools import combinations, product
from math import log

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from touchwood.torch_cnn import (
    AUDIO_EMBEDDING,
    IMU_EMBEDDING,
    TouchwoodCNN,
    _validation_loss,
    _validation_scheduler,
    _zone_matrix,
    cnn_fit_predict,
    fine_tune_head,
    fit_cnn,
    tensor_inputs,
)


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


@pytest.mark.parametrize(("boards", "sensors"), list(product(BOARD_SUBSETS, ("microphone", "imu", "both"))))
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


@pytest.mark.parametrize(
    ("boards", "sensors", "width", "with_extras"),
    [(("A",), "microphone", 0.5, False), (("A", "B"), "imu", 1.0, False), (("C", "A"), "both", 0.5, True)],
)
def test_sweep_architecture_and_copied_weights(boards, sensors, width, with_extras):
    keras = pytest.importorskip("keras")
    pytest.importorskip("sklearn")  # `touchwood.sweep` imports scikit-learn

    from touchwood import sweep, torch_cnn

    assert torch_cnn.CNN_BATCH_SIZE == sweep.CNN_BATCH_SIZE
    assert torch_cnn.CNN_EPOCHS == sweep.CNN_EPOCHS
    assert torch_cnn.CNN_PATIENCE == sweep.CNN_PATIENCE

    n_time, n_handcrafted = (len(boards) - 1, 7) if with_extras else (0, 0)
    configuration = sweep.Configuration(boards, sensors, with_extras, (4, 2), "cnn")
    reference = sweep.build_cnn(configuration, n_time, 3, width, n_handcrafted=n_handcrafted)
    model = TouchwoodCNN(boards, sensors, 3, width=width, n_time=n_time, n_handcrafted=n_handcrafted).eval()
    assert sum(parameter.numel() for parameter in model.parameters()) == sum(
        int(np.prod(weight.shape)) for weight in reference.trainable_weights
    )
    assert reference.count_params() == sum(
        value.numel() for name, value in model.state_dict().items() if not name.endswith("num_batches_tracked")
    )

    def copy_dense(layer, source):
        weights, bias = source.get_weights()
        layer.weight.copy_(torch.from_numpy(weights.T))
        layer.bias.copy_(torch.from_numpy(bias))

    with torch.no_grad():
        for sensor, encoder in model.encoders.items():
            source_layers = (layer for layer in reference.get_layer(f"{sensor}_encoder").layers if layer.weights)
            target_layers = (
                layer for layer in encoder.modules() if isinstance(layer, torch.nn.Conv2d | torch.nn.BatchNorm2d)
            )
            for layer, source in zip(target_layers, source_layers, strict=True):
                if isinstance(layer, torch.nn.Conv2d):
                    weights, bias = source.get_weights()
                    axes = (2, 3, 0, 1) if isinstance(source, keras.layers.DepthwiseConv2D) else (3, 2, 0, 1)
                    layer.weight.copy_(torch.from_numpy(weights.transpose(axes)))
                    layer.bias.copy_(torch.from_numpy(bias))
                else:
                    for target, values in zip(
                        (layer.weight, layer.bias, layer.running_mean, layer.running_var),
                        source.get_weights(),
                        strict=True,
                    ):
                        target.copy_(torch.from_numpy(values))
        copy_dense(model.head[1], reference.get_layer("head").get_layer("h_dense"))
        copy_dense(model.head[3], reference.get_layer("head").get_layer("h_out"))
        for name, layer in model.auxiliary.items():
            copy_dense(layer, reference.get_layer(f"aux_{name}"))

        inputs = window_inputs(boards, sensors, time=with_extras, handcrafted=with_extras)
        expected = reference(inputs, training=False)
        actual = model(tensor_inputs(inputs))
        assert actual.keys() == expected.keys()
        for name, logits in actual.items():
            assert tuple(logits.shape) == tuple(expected[name].shape)
            np.testing.assert_allclose(logits.softmax(dim=1).numpy(), expected[name].numpy(), atol=1e-6)


@pytest.mark.parametrize(
    ("sensor", "length", "channels", "embedding"),
    [("audio", 800, 1, AUDIO_EMBEDDING), ("imu", 100, 6, IMU_EMBEDDING)],
)
def test_encoder_pool_and_embedding_dimensions(sensor, length, channels, embedding):
    encoder = TouchwoodCNN(("A",), "both", 3).encoders[sensor].eval()
    pool_widths = []
    with (
        encoder[-2].register_forward_pre_hook(lambda module, inputs: pool_widths.append(inputs[0].shape[-1])),
        torch.inference_mode(),
    ):
        features = encoder(torch.zeros(2, 1, length, channels))
    assert encoder[-2].kernel_size == (1, 46)
    assert pool_widths == [46]
    assert features.shape == (2, embedding)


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


def test_restore_best_weights_from_second_epoch(training_data, monkeypatch):
    inputs, fit, validation, _, targets, options = training_data
    forward = TouchwoodCNN.forward
    validation_calls = 0

    def controlled_validation(model, batch):
        nonlocal validation_calls
        if model.training:
            return forward(model, batch)
        validation_calls += 1
        scores = [8.0, 0.0, 0.0, 0.0] if validation_calls == 2 else [0.0, 8.0, 0.0, 0.0]
        return {"zone": torch.tensor(scores).expand(len(batch["imu_A"]), -1)}

    monkeypatch.setattr(TouchwoodCNN, "forward", controlled_validation)
    arguments = (inputs, fit, validation, targets, np.zeros(len(validation), dtype=int), np.arange(4))
    at_best = fit_cnn(*arguments, epochs=2, **options)
    validation_calls = 0
    stopped = fit_cnn(*arguments, epochs=8, patience=2, **options)
    assert (stopped.epochs, stopped.best_epoch, stopped.validation_accuracy) == (4, 2, 1.0)
    for name, values in at_best.model.state_dict().items():
        torch.testing.assert_close(stopped.model.state_dict()[name], values, atol=0, rtol=0)


def test_validation_loss_uses_class_probabilities_or_summed_zone_probabilities():
    logits = torch.tensor([[2.0, 0.5, -0.5], [1.0, -1.0, 2.0]])
    targets = torch.tensor([2, 0])
    torch.testing.assert_close(
        _validation_loss(logits * 50, targets, torch.eye(3)), torch.nn.functional.cross_entropy(logits * 50, targets)
    )
    mapping = _zone_matrix(np.arange(3), np.array([0, 1, 0]), None)
    probabilities = logits.softmax(dim=1)
    expected = -torch.stack((probabilities[0, 1], probabilities[1, 0] + probabilities[1, 2])).log().mean()
    torch.testing.assert_close(_validation_loss(logits, torch.tensor([1, 0]), mapping), expected)


def test_validation_loss_gives_a_finite_value_to_a_zone_without_fit_class():
    logits = torch.tensor([[2.0, 0.5], [1.0, -1.0]])
    # Zone 2 has no fit class: its tap counts as a probability of 1e-7.
    mapping = _zone_matrix(np.arange(2), np.array([0, 1]), 3)
    probabilities = logits.softmax(dim=1)
    expected = -(probabilities[0, 0].log() + log(1e-7)) / 2
    loss = _validation_loss(logits, torch.tensor([0, 2]), mapping)
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("reduce_on_zone_accuracy", [False, True])
def test_fit_passes_the_selected_validation_metric_to_the_scheduler(
    reduce_on_zone_accuracy, training_data, monkeypatch
):
    inputs, fit, validation, _, targets, options = training_data
    forward = TouchwoodCNN.forward
    step = torch.optim.lr_scheduler.ReduceLROnPlateau.step
    observed = []

    def controlled_validation(model, batch):
        if model.training:
            return forward(model, batch)
        # The highest class probability is in zone 1. The highest zone probability is in zone 0.
        logits = torch.tensor([0.32, 0.28, 0.26, 0.14]).log()
        return {"zone": logits.expand(len(batch["imu_A"]), -1)}

    def record_metric(scheduler, metric):
        observed.append((scheduler.mode, metric))
        step(scheduler, metric)

    monkeypatch.setattr(TouchwoodCNN, "forward", controlled_validation)
    monkeypatch.setattr(torch.optim.lr_scheduler.ReduceLROnPlateau, "step", record_metric)
    fit_cnn(
        inputs,
        fit,
        validation,
        targets,
        np.zeros(len(validation), dtype=int),
        np.array([1, 0, 0, 1]),
        epochs=2,
        reduce_on_zone_accuracy=reduce_on_zone_accuracy,
        **options,
    )
    direction = "max" if reduce_on_zone_accuracy else "min"
    value = 1.0 if reduce_on_zone_accuracy else -log(0.54)
    assert [mode for mode, _ in observed] == [direction] * 2
    assert [metric for _, metric in observed] == pytest.approx([value] * 2)


@pytest.mark.parametrize("mode, improved", [("min", 0.5), ("max", 1.5)])
def test_plateau_halves_learning_rate_after_seven_bad_epochs(mode, improved):
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=0.003)
    scheduler = _validation_scheduler(optimizer, 15, mode)
    scheduler.step(1.0)
    scheduler.step(improved)
    for _ in range(6):
        scheduler.step(improved)
        assert optimizer.param_groups[0]["lr"] == 0.003
    scheduler.step(improved)
    assert optimizer.param_groups[0]["lr"] == 0.0015


@pytest.mark.parametrize(
    ("mapping", "n_zones", "message"),
    [
        ({0: 0}, None, "entry for each fit class"),
        ({0: 0, 1: 1.5}, None, "zone indices must be integers"),
        (np.array([]), None, "entry for each fit class"),
        (np.array(0), None, "zone index or probability row"),
        (np.array([0, -1]), None, "zone indices must be integers"),
        (np.array([0, 2]), 2, "zone indices must be integers"),
        (np.eye(2), 3, "invalid values or dimensions"),
        (np.array([[2, -1], [1, 0]]), None, "invalid values or dimensions"),
        (np.array([[0, 0], [1, 0]]), None, "total probability of one"),
        (np.array([[np.nan, 0], [1, 0]]), None, "total probability of one"),
    ],
)
def test_zone_matrix_rejects_invalid_maps(mapping, n_zones, message):
    with pytest.raises(ValueError, match=message):
        _zone_matrix(np.arange(2), mapping, n_zones)


def test_fit_rejects_validation_rows_present_in_training(training_data):
    inputs, fit, _, _, targets, options = training_data
    with pytest.raises(ValueError, match="must be disjoint"):
        fit_cnn(inputs, fit, fit[-2:], targets, np.zeros(2, dtype=int), np.arange(4), **options)


def test_the_head_fine_tuning_changes_only_the_head():
    inputs = window_inputs(("A",), "imu", taps=40)
    rows, zones = np.arange(40), np.tile([0, 1], 20)
    result = fit_cnn(
        inputs,
        rows[:24],
        rows[24:32],
        zones[:24],
        zones[24:32],
        np.arange(2),
        boards=("A",),
        sensors="imu",
        seed=0,
        learning_rate=0.003,
        epochs=2,
    )
    before = {name: value.clone() for name, value in result.model.state_dict().items()}
    tuned = fine_tune_head(result, inputs, rows[32:], zones[32:], seed=0, epochs=3)
    after = tuned.model.state_dict()
    changed = {name for name in before if not torch.equal(before[name], after[name])}
    assert changed == {"head.1.weight", "head.1.bias", "head.3.weight", "head.3.bias"}
    # The source fit does not change.
    assert all(torch.equal(before[name], value) for name, value in result.model.state_dict().items())
    with pytest.raises(ValueError, match="calibration"):
        fine_tune_head(result, inputs, rows[:0], zones[:0], seed=0)
