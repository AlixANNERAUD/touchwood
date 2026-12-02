"""The CNN learner of the sweep (loads TensorFlow, so it has its own file)."""

import numpy as np
import pytest
from sweep_data import make_dataset, margined

from touchwood import sweep as S

PLAN = S.Plan(outer_folds=3, inner_folds=2, seeds=(0,), cnn_epochs=2, quick=True)


@pytest.mark.parametrize(
    ("boards", "sensors", "time"),
    [(("A",), "microphone", False), (("A", "B"), "both", True), (("B",), "imu", False)],
)
def test_the_cnn_trains_and_predicts(boards, sensors, time):
    dataset = make_dataset(boards=("A", "B"))
    data = dataset.for_configuration(S.Configuration(boards, sensors, time, (4, 2), "cnn"))
    train, test = S.make_folds(data.y, data.groups, 3, 0)[0]
    prediction = S.cnn_fit_predict(data, {"width": 0.5, "learning_rate": 0.003}, train, test, 0, PLAN)
    assert prediction.shape == (len(test),)
    assert prediction.min() >= 0 and prediction.max() < 8


def test_a_cnn_unit_writes_a_result(tmp_path):
    dataset = make_dataset(boards=("A", "B"))
    configuration = S.Configuration(("A", "B"), "both", True, (4, 2), "cnn")
    report = S.run(dataset, [S.Unit(configuration, 0, 0)], PLAN, tmp_path, log=lambda _: None)
    assert report.done == 1 and not report.failed
    result = next(tmp_path.glob("*/*.json")).read_text()
    assert np.array(__import__("json").loads(result)["confusion_matrix"]).sum() > 0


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


def test_the_cnn_aug_validation_and_test_taps_are_not_augmented(monkeypatch):
    dataset = make_dataset()
    seen = []
    original = S.augment_cnn_inputs
    monkeypatch.setattr(
        S, "augment_cnn_inputs", lambda d, t, rows, rng: seen.append(rows.copy()) or original(d, t, rows, rng)
    )
    data = margined(dataset).for_configuration(S.Configuration(("A",), "imu", False, (4, 2), "cnn_aug"))
    train, test = S.make_folds(data.y, data.groups, 3, 0)[0]
    S.cnn_fit_predict(data, {"width": 0.5, "learning_rate": 0.003}, train, test, 0, PLAN)
    fit_rows, validation_rows = S.inner_folds(data.y, data.groups, train, S.CNN_VALIDATION_FOLDS, 0)[0]
    augmented = np.concatenate(seen)
    assert set(augmented) == set(fit_rows)
    assert not set(augmented) & (set(validation_rows) | set(test))
    batches = int(np.ceil(len(fit_rows) / S.CNN_BATCH_SIZE))
    last, before = seen[-batches:], seen[-2 * batches : -batches]  # Keras can read batches before the first epoch
    assert sorted(np.concatenate(last)) == sorted(np.concatenate(before)) == sorted(fit_rows)
    # A new composition of the batches in each epoch, not only a new order of the same batches.
    assert {frozenset(b) for b in last} != {frozenset(b) for b in before}
