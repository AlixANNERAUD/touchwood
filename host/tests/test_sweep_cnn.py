"""Exercise the sweep CNNs with both training backends."""

from dataclasses import replace

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from sweep_data import make_dataset, margined

from touchwood import sweep as S
from touchwood.features import audio_features, imu_features

PLAN = S.Plan(outer_folds=3, inner_folds=2, seeds=(0,), cnn_epochs=2, quick=True)
KERAS_PLAN = replace(PLAN, cnn_backend="keras")


@pytest.mark.parametrize(
    ("boards", "sensors", "time"),
    [(("A",), "microphone", False), (("A", "B"), "both", True), (("B",), "imu", False)],
)
def test_the_cnn_trains_and_predicts(boards, sensors, time):
    dataset = make_dataset(boards=("A", "B"))
    data = dataset.for_configuration(S.Configuration(boards, sensors, time, (4, 2), "cnn"))
    train, test = S.make_folds(data.y, data.groups, 3, 0)[0]
    scored = S.cnn_fit_predict(data, {"width": 0.5, "learning_rate": 0.003}, train, test, 0, PLAN, return_scores=True)
    assert scored.labels.shape == (len(test),)
    assert scored.scores.shape == (len(test), data.n_zones)
    np.testing.assert_array_equal(scored.classes, np.arange(data.n_zones))
    np.testing.assert_array_equal(scored.classes[scored.scores.argmax(axis=1)], scored.labels)
    np.testing.assert_allclose(scored.scores.sum(axis=1), 1, atol=1e-6)


@pytest.mark.parametrize(("boards", "sensors", "time"), [(("A",), "microphone", False), (("A", "B"), "both", True)])
def test_the_hybrid_cnn_trains_and_predicts_with_the_handcrafted_features_in_its_head(
    boards, sensors, time, monkeypatch
):
    import keras

    dataset = make_dataset(boards=("A", "B"))
    configuration = S.Configuration(boards, sensors, time, (4, 2), "cnn_hybrid")
    data = dataset.for_configuration(configuration)
    train, test = S.make_folds(data.y, data.groups, 3, 0)[0]
    built, fitted = [], []
    original = S.build_cnn

    def build(*arguments, **options):
        built.append(original(*arguments, **options))
        return built[-1]

    fit = keras.Model.fit
    monkeypatch.setattr(S, "build_cnn", build)
    monkeypatch.setattr(keras.Model, "fit", lambda self, x, *a, **k: fitted.append(x) or fit(self, x, *a, **k))
    prediction = S.cnn_fit_predict(data, {"width": 0.5, "learning_rate": 0.003}, train, test, 0, KERAS_PLAN)
    assert prediction.shape == (len(test),) and prediction.min() >= 0 and prediction.max() < 8
    (model,) = built
    width = data.handcrafted.shape[1]
    assert model.get_layer("handcrafted").output.shape[-1] == width
    plain = original(configuration, 0 if data.time is None else data.time.shape[1], 8, 0.5)
    assert model.get_layer("head").input_shape[-1] == plain.get_layer("head").input_shape[-1] + width
    ((inputs,),) = [fitted]
    fit_rows, _ = S.inner_folds(data.y, data.groups, train, S.CNN_VALIDATION_FOLDS, 0)[0]
    assert np.array_equal(inputs["handcrafted"], S.scaled_handcrafted(data, train)[fit_rows])  # no augmentation


@pytest.mark.parametrize("model", S.CNN_MODELS)
def test_torch_cnn_unit_scores_single_and_double_taps(model):
    dataset = margined(make_dataset(boards=("A", "B"), conditions=("knuckle",)))
    configuration = S.Configuration(("A", "B"), "both", True, (4, 2), model)
    plan = replace(PLAN, inner_folds=0, cnn_widths=(1.5,), cnn_learning_rates=(0.003,))
    result = S.evaluate_unit(dataset, S.Unit(configuration, 0, 0), plan)
    assert result["cnn_backend"] == "torch"
    assert result["chosen_parameters"] == {"width": 1.5, "learning_rate": 0.003}
    assert np.asarray(result["confusion_matrix"]).sum() == result["n_test"]
    assert result["n_double_tap_pairs"] > 0
    assert 0 <= result["double_tap_accuracy"] <= 1


@pytest.mark.parametrize("model", S.CNN_MODELS)
def test_both_backends_receive_the_same_inputs_and_targets(model, monkeypatch):
    from touchwood import torch_cnn

    sample = margined(make_dataset(boards=("A", "B"), conditions=("knuckle", "handle")))
    dataset = S.Dataset(sample.raw, sample.labels, conditions=("knuckle",), train_extra_conditions=("handle",))
    configuration = S.Configuration(("A", "B"), "both", True, (4, 2), model)
    data = dataset.for_configuration(configuration)
    unit = S.Unit(configuration, 0, 0)
    calls = []

    def record(inputs, fit_rows, validation_rows, test_rows, fit_targets, validation_zones, class_to_zone, **options):
        calls.append(
            (inputs, fit_rows, validation_rows, test_rows, fit_targets, validation_zones, class_to_zone, options)
        )
        return np.eye(options["n_zones"])[data.y[test_rows]]

    monkeypatch.setattr(torch_cnn, "cnn_fit_predict", record)
    monkeypatch.setattr(S, "keras_fit_scores", record)
    for backend in S.CNN_BACKENDS:
        S.evaluate_unit(dataset, unit, replace(PLAN, inner_folds=0, cnn_backend=backend))

    torch_call, keras_call = calls
    inputs, fit_rows, validation_rows, test_rows, _, validation_zones, _, options = torch_call
    for torch_array, keras_array in zip(torch_call[1:7], keras_call[1:7], strict=True):
        np.testing.assert_array_equal(torch_array, keras_array)
    assert inputs.keys() == keras_call[0].keys()
    for name in inputs:
        np.testing.assert_array_equal(inputs[name], keras_call[0][name], err_msg=name)
    assert options["reduce_on_zone_accuracy"] is (model in S.POINT_MODELS)
    np.testing.assert_array_equal(validation_zones, data.y[validation_rows])

    extra = fit_rows[~dataset.primary[fit_rows]]
    assert len(extra) > 0
    assert dataset.primary[validation_rows].all() and dataset.primary[test_rows].all()
    assert np.isin(dataset.point[extra], dataset.point[fit_rows[dataset.primary[fit_rows]]]).all()
    if model in S.HYBRID_MODELS:
        primary_train = data.rows[~np.isin(data.rows, test_rows)]
        train = np.concatenate([primary_train, extra])
        np.testing.assert_allclose(inputs["handcrafted"], S.scaled_handcrafted(data, train))


def test_a_cnn_unit_writes_a_result(tmp_path):
    dataset = make_dataset(boards=("A", "B"))
    configuration = S.Configuration(("A", "B"), "both", True, (4, 2), "cnn")
    report = S.run(dataset, [S.Unit(configuration, 0, 0)], PLAN, tmp_path, log=lambda _: None)
    assert report.done == 1 and not report.failed
    result = S.read_result(next(tmp_path.glob("*/*.json")))
    assert result["cnn_backend"] == "torch"


def test_the_cnn_refuses_a_zone_grid_with_one_tap_per_zone():
    dataset = make_dataset(boards=("A", "B"))
    configuration = S.Configuration(("A",), "microphone", False, (16, 8), "cnn")
    data = dataset.for_configuration(configuration)
    train, test = S.make_folds(data.y, data.groups, 2, 0)[0]
    assert len(set(data.y[train])) == len(train)  # one tap per zone: no validation set is possible
    with pytest.raises(ValueError, match="validation"):
        S.cnn_fit_predict(data, {"width": 0.5, "learning_rate": 0.003}, train, test, 0, PLAN)


def test_a_cnn_unit_on_the_grid_8x4_runs_through_the_inner_loop(tmp_path):
    dataset = make_dataset(boards=("A", "B"))
    configuration = S.Configuration(("A", "B"), "microphone", False, (8, 4), "cnn")
    report = S.run(dataset, [S.Unit(configuration, 0, 0)], PLAN, tmp_path, log=lambda _: None)
    assert report.done == 1 and not report.failed
    result = S.read_result(next(tmp_path.glob("*/*.json")))
    assert result["inner_folds"] == PLAN.inner_folds and result["n_zones"] == 32


@pytest.mark.parametrize("plan", [PLAN, KERAS_PLAN], ids=["torch", "keras"])
@pytest.mark.parametrize("model", ["cnn_aug", "cnn_hybrid_aug"])
def test_validation_and_test_taps_are_not_augmented(model, plan, monkeypatch):
    augmented_hybrid = model == "cnn_hybrid_aug"
    dataset = margined(make_dataset(boards=("A",), conditions=("extra", "knuckle")))
    dataset = S.Dataset(
        dataset.raw,
        dataset.labels,
        conditions=("knuckle",),
        train_extra_conditions=("extra",) if augmented_hybrid else (),
    )
    seen = []
    original = S.augment_cnn_inputs
    monkeypatch.setattr(
        S, "augment_cnn_inputs", lambda d, t, rows, rng: seen.append(rows.copy()) or original(d, t, rows, rng)
    )
    data = dataset.for_configuration(S.Configuration(("A",), "imu", False, (4, 2), model))
    train, test = (data.rows[rows] for rows in S.make_folds(data.y[data.rows], data.groups[data.rows], 3, 0)[0])
    fit_rows, validation_rows = S.cnn_validation_split(data, train, 0)
    if augmented_hybrid:
        extra = np.flatnonzero(~dataset.primary & np.isin(dataset.point, dataset.point[train]))
        train = np.r_[train, extra]
        fit_rows = np.r_[fit_rows, extra[np.isin(dataset.point[extra], dataset.point[fit_rows])]]
    S.cnn_fit_predict(data, {"width": 0.5, "learning_rate": 0.003}, train, test, 0, plan)
    augmented = np.concatenate(seen)
    assert set(augmented) == set(fit_rows)
    assert not set(augmented) & (set(validation_rows) | set(test))
    batches = int(np.ceil(len(fit_rows) / S.CNN_BATCH_SIZE))
    last, before = seen[-batches:], seen[-2 * batches : -batches]  # Keras can read batches before the first epoch
    assert sorted(np.concatenate(last)) == sorted(np.concatenate(before)) == sorted(fit_rows)
    # A new composition of the batches in each epoch, not only a new order of the same batches.
    assert {frozenset(b) for b in last} != {frozenset(b) for b in before}


def test_hybrid_augmentation_recomputes_ordered_features_from_the_augmented_windows(monkeypatch):
    dataset = margined(make_dataset(boards=("A", "B")))
    configuration = S.Configuration(("A", "B"), "both", True, (4, 2), "cnn_hybrid_aug")
    data = dataset.for_configuration(configuration)
    train = np.arange(60)
    rows = train[:8]
    seen = []
    convert = S.cnn_model_inputs

    def capture(windows, configuration, imu_scale):
        seen.append(windows)
        return convert(windows, configuration, imu_scale)

    monkeypatch.setattr(S, "cnn_model_inputs", capture)
    augmented = S.augment_cnn_inputs(data, train, rows, np.random.default_rng(42))
    (windows,) = seen
    expected = np.hstack(
        [
            feature(windows[f"{sensor}_{board}"])
            for board in configuration.boards
            for sensor, feature in (("audio", audio_features), ("imu", imu_features))
        ]
    )
    expected = StandardScaler().fit(data.handcrafted[train]).transform(expected)
    np.testing.assert_allclose(augmented["handcrafted"], expected, atol=1e-6)
    assert not np.allclose(augmented["handcrafted"], S.scaled_handcrafted(data, train)[rows])


def test_point_scores_sum_into_zones_in_zone_order():
    point_scores = np.array([[0.3, 0.4, 0.3], [0.2, 0.6, 0.2]], dtype=np.float32)
    zone_scores = S.point_to_zone_scores(point_scores, np.array([3, 1, 3]), 4)
    np.testing.assert_allclose(zone_scores, [[0, 0.4, 0, 0.6], [0, 0.6, 0, 0.4]])
    np.testing.assert_array_equal(zone_scores.argmax(axis=1), [3, 1])


@pytest.mark.parametrize("sensors", S.SENSORS)
def test_hybrid_augmentation_preserves_features_without_perturbations(sensors):
    class AlmostNoNoise:
        def integers(self, low, high, size):
            return np.zeros(size, dtype=int)

        def uniform(self, low, high, size):
            return np.full(size, 400.0) if low > 0 else np.zeros(size)

        def normal(self, mean, standard_deviation, size):
            return np.random.default_rng(42).standard_normal(size)

    dataset = margined(make_dataset(boards=("A", "B")))
    configuration = S.Configuration(("A", "B"), sensors, False, (4, 2), "cnn_hybrid_aug")
    data = dataset.for_configuration(configuration)
    train = np.arange(60)
    rows = train[:8]
    augmented = S.augment_cnn_inputs(data, train, rows, AlmostNoNoise())
    np.testing.assert_allclose(augmented["handcrafted"], S.scaled_handcrafted(data, train)[rows], atol=1e-5)


@pytest.mark.parametrize("model,width", [("cnn_points", 2.0), ("cnn_hybrid_points", 1.5)])
def test_point_models_train_on_fit_points_and_monitor_and_return_zone_scores(model, width, monkeypatch):
    import keras

    dataset = make_dataset(boards=("A",))
    data = dataset.for_configuration(S.Configuration(("A",), "both", False, (4, 2), model))
    train, test = S.make_folds(data.y, data.groups, PLAN.outer_folds, 0)[0]
    fit_rows, validation_rows = S.cnn_validation_split(data, train, 0)
    points = np.unique(dataset.point[fit_rows])
    assert not np.isin(dataset.point[np.r_[validation_rows, test]], points).any()
    fit = keras.Model.fit
    history = []
    aggregate = S.point_to_zone_scores
    expected_zones = dataset.zone_of_point((4, 2))[points]
    mappings = []

    def check_point_zones(scores, point_zones, n_zones):
        np.testing.assert_array_equal(point_zones, expected_zones)
        mappings.append(point_zones)
        return aggregate(scores, point_zones, n_zones)

    def check_targets(network, inputs, targets, **options):
        assert network.get_layer("head").output_shape[-1] == len(points)
        assert ("handcrafted" in inputs) == (model == "cnn_hybrid_points")
        assert set(targets) == {"zone", "aux_audio_A", "aux_imu_A"}
        for labels in targets.values():
            np.testing.assert_array_equal(labels, np.searchsorted(points, dataset.point[fit_rows]))
        assert [callback.monitor for callback in options["callbacks"][-2:]] == ["val_zone_accuracy"] * 2
        fitted = fit(network, inputs, targets, **options)
        history.append(fitted.history)
        return fitted

    monkeypatch.setattr(keras.Model, "fit", check_targets)
    monkeypatch.setattr(S, "point_to_zone_scores", check_point_zones)
    scored = S.cnn_fit_predict(
        data, {"width": width, "learning_rate": 0.003}, train, test, 0, KERAS_PLAN, return_scores=True
    )
    assert len(history[0]["val_zone_accuracy"]) == PLAN.cnn_epochs
    assert len(mappings) == PLAN.cnn_epochs + 1
    assert scored.scores.shape == (len(test), data.n_zones)
    np.testing.assert_array_equal(scored.classes, np.arange(data.n_zones))
    np.testing.assert_array_equal(scored.labels, scored.scores.argmax(axis=1))
    np.testing.assert_allclose(scored.scores.sum(axis=1), 1, atol=1e-6)
