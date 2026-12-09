"""Folds, nested cross-validation, restart and sharding of the sweep."""

import importlib.util
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sweep_data import configurations_of, make_dataset, margined, record_worker_process

from touchwood import sweep as S
from touchwood.features import AUDIO_FEATURES, IMU_FEATURES, audio_features, imu_features

PLAN = S.Plan(outer_folds=3, inner_folds=2, seeds=(0, 1), quick=True)
CHEAP = ["knn", "logreg"]


@pytest.fixture(scope="module")
def dataset():
    return make_dataset()


def data_for(dataset, zones=(4, 2), model="knn", boards=("A", "B"), sensors="both", time=False):
    return dataset.for_configuration(S.Configuration(boards, sensors, time, zones, model))


@pytest.mark.parametrize("zones", [(4, 2), (8, 4)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_folds_never_split_a_tap_point(dataset, zones, seed):
    data = data_for(dataset, zones)
    assert data.grouping == "point"
    folds = S.make_folds(data.y, data.groups, 5, seed)
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(dataset.taps))
    for train, test in folds:
        assert not set(dataset.point[train]) & set(dataset.point[test])
        assert not set(train) & set(test)
        assert set(data.y[test]) <= set(data.y[train])  # no zone is new to the model
        if zones == (4, 2):  # 16 points per zone: stratified, every zone is in every test fold
            assert set(data.y[test]) == set(range(8))


def test_a_zone_as_small_as_a_point_groups_the_taps_one_by_one(dataset):
    data = data_for(dataset, (16, 8))
    assert data.grouping == "tap"
    folds = S.make_folds(data.y, data.groups, 2, 0)
    for train, test in folds:
        assert not set(train) & set(test)
        assert len(train) + len(test) == dataset.taps


def test_the_folds_depend_on_the_seed_and_not_on_the_configuration(dataset):
    first = S.make_folds(data_for(dataset).y, data_for(dataset).groups, 3, 0)
    again = S.make_folds(data_for(dataset, boards=("A",), model="rf").y, data_for(dataset).groups, 3, 0)
    other = S.make_folds(data_for(dataset).y, data_for(dataset).groups, 3, 1)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(first, again))
    assert not all(np.array_equal(a[1], b[1]) for a, b in zip(first, other))


def test_inner_folds_stay_inside_the_training_part(dataset):
    data = data_for(dataset)
    train, test = S.make_folds(data.y, data.groups, 5, 0)[0]
    inner = S.inner_folds(data.y, data.groups, train, 3, 0)
    assert len(inner) == 3
    assert sorted(np.concatenate([test_rows for _, test_rows in inner])) == sorted(train)
    for train_rows, test_rows in inner:
        assert set(train_rows) | set(test_rows) == set(train)
        assert not set(train_rows) & set(test_rows)
        assert not set(dataset.point[train_rows]) & set(dataset.point[test_rows])
        assert not (set(train_rows) | set(test_rows)) & set(test)


@pytest.mark.parametrize("zones", [(4, 2), (8, 4)])
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
def test_a_training_subset_keeps_whole_points_and_every_zone(dataset, zones, fraction):
    data = data_for(dataset, zones)
    for fold, (train, test) in enumerate(S.make_folds(data.y, data.groups, 5, 1)):
        subset = S.training_subset(data, train, 1, fold, fraction)
        assert set(subset) < set(train) and not set(subset) & set(test)
        assert len(set(subset)) == len(subset)
        assert set(data.y[subset]) == set(data.y[train]) == set(range(data.n_zones))
        points = np.unique(dataset.point[subset])
        assert set(subset) == set(train[np.isin(dataset.point[train], points)])  # both taps of each point
        wanted = max(round(fraction * len(np.unique(dataset.point[train]))), data.n_zones)
        assert abs(len(points) - wanted) <= (1 if wanted > data.n_zones else 6)
        per_zone = np.bincount(data.y[subset])
        shares = fraction * np.bincount(data.y[train])
        assert np.all(np.abs(per_zone - np.maximum(shares, 2)) <= 2)  # stratified: 2 taps for each point


def test_a_training_subset_depends_on_the_seed_the_fold_and_the_fraction_only(dataset):
    data = data_for(dataset)
    train, _ = S.make_folds(data.y, data.groups, 5, 0)[0]
    reference = S.training_subset(data, train, 7, 2, 0.5)
    for other in ({"model": "cnn", "boards": ("A",), "sensors": "microphone"}, {"model": "riemann", "time": True}):
        assert np.array_equal(reference, S.training_subset(data_for(dataset, **other), train, 7, 2, 0.5))
    assert not np.array_equal(reference, S.training_subset(data, train, 8, 2, 0.5))
    assert not np.array_equal(reference, S.training_subset(data, train, 7, 3, 0.5))
    assert len(S.training_subset(data, train, 7, 2, 0.25)) < len(reference)
    with pytest.raises(ValueError, match="fraction"):
        S.training_subset(data, train, 7, 2, 0.0)


def test_a_reduced_unit_uses_the_subset_in_every_fit_and_the_same_test_fold(dataset, monkeypatch):
    calls = []

    def spy(data, parameters, train, test, seed, plan):
        calls.append((np.array(train), np.array(test)))
        return np.zeros(len(test), dtype=int)

    monkeypatch.setitem(S.LEARNERS, "spy", spy)
    monkeypatch.setitem(S.QUICK_GRIDS, "spy", {"a": [1, 2]})
    configuration = S.Configuration(("A",), "microphone", False, (4, 2), "spy", 0.25)
    result = S.evaluate_unit(dataset, S.Unit(configuration, 1, 2), PLAN)
    data = dataset.for_configuration(configuration)
    outer_train, outer_test = S.make_folds(data.y, data.groups, PLAN.outer_folds, 1)[2]
    subset = S.training_subset(data, outer_train, 1, 2, 0.25)
    for train, test in calls[:-1]:
        assert (set(train) | set(test)) <= set(subset)
    assert np.array_equal(calls[-1][0], subset) and np.array_equal(calls[-1][1], outer_test)
    assert result["train_fraction"] == 0.25
    assert result["n_train"] == len(subset) < len(outer_train) / 3
    assert result["configuration"]["train_fraction"] == 0.25


def test_a_training_fraction_of_one_keeps_the_key_the_path_and_the_training_rows(dataset, tmp_path):
    full = S.Configuration(("A", "B"), "both", False, (4, 2), "logreg", 1.0)
    assert S.Unit(full, 0, 1).key == "AB-both-notime-4x2-logreg/seed0-fold1"
    assert S.Unit(full, 0, 1).path(tmp_path) == tmp_path / "AB-both-notime-4x2-logreg" / "seed0-fold1.json"
    reduced = S.Configuration(("A", "B"), "both", False, (4, 2), "logreg", 0.25)
    assert S.Unit(reduced, 0, 1).key == "AB-both-notime-4x2-logreg-fraction0.25/seed0-fold1"
    data = dataset.for_configuration(full)
    train, _ = S.make_folds(data.y, data.groups, 5, 0)[0]
    assert np.array_equal(S.training_subset(data, train, 0, 0, 1.0), train)
    result = S.evaluate_unit(dataset, S.Unit(full, 0, 1), PLAN)
    assert result["train_fraction"] == 1.0 and result["inner_grouping"] == result["grouping"] == "point"


def test_the_grid_has_one_configuration_for_each_training_fraction(dataset):
    grid = S.build_grid(dataset, [(4, 2)], ["knn"], train_fractions=(0.25, 1.0))
    assert len(grid.configurations) == 2 * len(configurations_of(dataset, [(4, 2)], ["knn"]))
    assert {c.train_fraction for c in grid.configurations} == {0.25, 1.0}
    assert len({c.key for c in grid.configurations}) == len(grid.configurations)
    assert not grid.excluded


def test_the_grid_report_says_why_a_training_fraction_is_left_out(dataset):
    grid = S.build_grid(dataset, [(8, 4), (16, 8)], ["knn", "cnn"], train_fractions=(0.25, 0.5, 1.0))
    kept = {(c.zones, c.model, c.train_fraction) for c in grid.configurations}
    assert {f for zones, model, f in kept if zones == (16, 8)} == {1.0}
    assert {f for zones, model, f in kept if (zones, model) == ((8, 4), "knn")} == {0.25, 0.5, 1.0}
    assert {f for zones, model, f in kept if (zones, model) == ((8, 4), "cnn")} == {0.5, 1.0}
    reasons = " | ".join(grid.excluded)
    assert "training fraction below 1 on the zone grid 16x8" in reasons
    assert "cnn with training fraction 0.25 on the zone grid 8x4" in reasons
    assert "cnn on the zone grid 16x8" in reasons
    boards = len(configurations_of(dataset, [(8, 4)], ["knn"]))
    assert sum(grid.excluded.values()) == boards * (2 * 2 + 1 + 1)  # 16x8 fractions, 16x8 cnn, 8x4 cnn


def test_the_inner_folds_group_by_tap_only_when_a_fraction_leaves_one_point_per_zone(dataset):
    data = data_for(dataset, (8, 4))
    train, _ = S.make_folds(data.y, data.groups, 5, 0)[0]
    subset = S.training_subset(data, train, 0, 0, 0.25)
    groups, kind = S.selection_groups(data, subset, 0.25)
    assert kind == "tap"
    for inner_train, inner_test in S.inner_folds(data.y, groups, subset, 3, 0):
        assert set(data.y[inner_test]) <= set(data.y[inner_train])
    for fraction, rows in ((0.5, S.training_subset(data, train, 0, 0, 0.5)), (1.0, train)):
        groups, kind = S.selection_groups(data, rows, fraction)
        assert kind == "point" and groups is data.groups
    configuration = S.Configuration(("A",), "microphone", False, (8, 4), "knn", 0.25)
    result = S.evaluate_unit(dataset, S.Unit(configuration, 0, 0), PLAN)
    assert result["inner_grouping"] == "tap" and result["grouping"] == "point"
    assert result["inner_accuracy"] > 0.0 and result["unseen_test_taps"] == 0


def test_a_smaller_training_fraction_makes_a_cnn_unit_cheaper():
    cost = [
        S.estimate_seconds(S.Unit(S.Configuration(("A",), "imu", False, (4, 2), "cnn", f), 0, 0), PLAN)
        for f in (0.25, 1.0)
    ]
    assert cost[0] < cost[1]


def test_the_command_line_reads_the_training_fractions(monkeypatch, capsys):
    module = sweep_script()
    assert module.plan_from(module.parse_arguments([])).train_fractions == (1.0,)
    arguments = module.parse_arguments(["--train-fractions", "0.25,1,1.0", "--quick"])
    assert module.plan_from(arguments).train_fractions == (0.25, 1.0)
    assert module.plan_from(arguments).quick
    for wrong in ("0", "1.5", "half", ""):
        with pytest.raises(SystemExit):
            module.parse_arguments(["--train-fractions", wrong])
    dataset = make_dataset(boards=("A",))
    monkeypatch.setattr(module.S, "load_raw", lambda source: (dataset.raw, dataset.labels))
    assert (
        module.main(
            [
                "--data",
                "x",
                "--models",
                "knn",
                "--train-fractions",
                "0.5,1",
                "--zones",
                "16x8",
                "--list",
                "--output",
                "unused",
            ]
        )
        == 0
    )
    assert "training fraction below 1 on the zone grid 16x8" in capsys.readouterr().out


def test_the_inner_loop_never_sees_the_outer_test_fold(dataset, monkeypatch):
    calls = []

    def spy(data, parameters, train, test, seed, plan):
        calls.append((np.array(train), np.array(test)))
        return np.zeros(len(test), dtype=int)

    monkeypatch.setitem(S.LEARNERS, "spy", spy)
    monkeypatch.setitem(S.GRIDS, "spy", {"a": [1, 2, 3]})
    monkeypatch.setitem(S.QUICK_GRIDS, "spy", {"a": [1, 2, 3]})
    configuration = S.Configuration(("A", "B"), "both", False, (4, 2), "spy")
    result = S.evaluate_unit(dataset, S.Unit(configuration, 1, 2), PLAN)
    data = dataset.for_configuration(configuration)
    outer_train, outer_test = S.make_folds(data.y, data.groups, PLAN.outer_folds, 1)[2]
    assert len(calls) == 3 * PLAN.inner_folds + 1
    for train, test in calls[:-1]:
        assert not (set(train) | set(test)) & set(outer_test)
        assert (set(train) | set(test)) <= set(outer_train)
    last_train, last_test = calls[-1]
    assert np.array_equal(last_train, outer_train) and np.array_equal(last_test, outer_test)
    assert result["n_test"] == len(outer_test)
    assert result["inner_accuracy"] >= 0.0


def test_the_cnn_scales_come_from_the_training_taps_only(dataset):
    data = data_for(dataset, model="cnn", time=True)
    train = np.arange(0, dataset.taps, 2)
    reference = S.cnn_inputs(data, train)
    changed = {key: np.array(value) for key, value in dataset.raw.items()}
    test = np.arange(1, dataset.taps, 2)
    changed["imu_A"][test] *= 1000.0
    changed["t_B"][test] += 500.0
    other = S.Dataset(changed, dataset.labels).for_configuration(data.configuration)
    inputs = S.cnn_inputs(other, train)
    for key in reference:
        assert np.array_equal(reference[key][train], inputs[key][train]), key


def test_the_cnn_hybrid_input_holds_the_handcrafted_features_scaled_with_the_training_taps(dataset):
    data = data_for(dataset, model="cnn_hybrid", time=True)
    train = np.arange(0, dataset.taps, 2)
    test = np.arange(1, dataset.taps, 2)
    reference = S.cnn_inputs(data, train)["handcrafted"]
    assert reference.shape == (dataset.taps, 2 * (AUDIO_FEATURES + IMU_FEATURES))  # no time-difference column
    assert data.time.shape[1] == 1 and data.matrix.shape[1] == reference.shape[1] + 1
    assert np.allclose(reference[train].mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(reference[train].std(axis=0), 1.0, atol=1e-3)
    changed = {key: np.array(value) for key, value in dataset.raw.items()}
    changed["imu_A"][test] *= 1000.0
    changed["audio_B"][test] *= 30.0
    other = S.Dataset(changed, dataset.labels).for_configuration(data.configuration)
    inputs = S.cnn_inputs(other, train)["handcrafted"]
    assert np.array_equal(reference[train], inputs[train])
    assert not np.array_equal(reference[test], inputs[test])
    assert "handcrafted" not in S.cnn_inputs(data_for(dataset, model="cnn", time=True), train)


def test_a_missing_handcrafted_value_gives_zero(dataset):
    data = data_for(dataset, model="cnn_hybrid")
    data.handcrafted = np.array(data.handcrafted)
    data.handcrafted[::3, 0] = np.nan
    data.handcrafted[:, 1] = np.nan
    scaled = S.scaled_handcrafted(data, np.arange(0, dataset.taps, 2))
    assert np.isfinite(scaled).all()
    assert np.all(scaled[::3, 0] == 0.0) and np.all(scaled[:, 1] == 0.0) and np.any(scaled[:, 0] != 0.0)


def random_covariances(count: int, size: int, seed: int = 0) -> np.ndarray:
    values = np.random.default_rng(seed).normal(size=(count, size, 3 * size))
    return values @ np.swapaxes(values, -1, -2) / (3 * size)


def test_the_tangent_space_takes_its_reference_from_the_fit_rows_only():
    flat = np.hstack([random_covariances(12, 6).reshape(12, -1), random_covariances(12, 8, 1).reshape(12, -1)])
    flat = np.hstack([flat, np.arange(12.0)[:, None]])
    transformer = S.TangentSpace((6, 8), n_extra=1).fit(flat[:6])
    transformed = transformer.transform(flat)
    assert transformed.shape == (12, 21 + 36 + 1)
    assert np.array_equal(transformed[:, -1], np.arange(12.0))
    changed = flat.copy()
    changed[6:, :-1] *= 50.0  # the rows that are not in the fit
    again = S.TangentSpace((6, 8), n_extra=1).fit(changed[:6])
    assert np.array_equal(transformed[:6], again.transform(changed)[:6])
    other = S.TangentSpace((6, 8), n_extra=1).fit(flat[6:])
    assert not np.allclose(transformed, other.transform(flat))
    for reference in transformer.references_:
        assert np.allclose(reference, reference.T) and np.all(np.linalg.eigvalsh(reference) > 0)


def test_the_tangent_space_is_the_whitened_matrix_logarithm():
    covariance = random_covariances(5, 6)
    flat = covariance.reshape(5, -1)
    one = S.TangentSpace((6,)).fit(flat[:1])
    assert np.allclose(one.references_[0], covariance[0])
    assert np.allclose(one.transform(flat[:1]), 0.0, atol=1e-9)  # the reference is the origin
    assert np.allclose(np.linalg.norm(one.transform(4.0 * flat[:1])), np.log(4.0) * np.sqrt(6))
    mixing = np.random.default_rng(3).normal(size=(6, 6)) + 3 * np.eye(6)
    mixed = (mixing @ covariance @ mixing.T).reshape(5, -1)
    # A linear mix of the channels does not change the distance of a tap to the reference tap.
    assert np.allclose(
        np.linalg.norm(S.TangentSpace((6,)).fit(mixed[:1]).transform(mixed), axis=1),
        np.linalg.norm(one.transform(flat), axis=1),
    )


@pytest.mark.parametrize(("sensors", "sizes"), [("microphone", (8, 8)), ("imu", (6, 6)), ("both", (8, 6, 8, 6))])
def test_the_covariances_are_symmetric_positive_definite_blocks_per_board_and_sensor(dataset, sensors, sizes):
    data = data_for(dataset, model="riemann", sensors=sensors, time=True)
    matrix, block_sizes = data.covariances
    assert block_sizes == sizes and matrix.shape == (dataset.taps, sum(n * n for n in sizes) + 1)
    assert np.array_equal(matrix[:, -1:], data.time, equal_nan=True)
    offset = 0
    for size in sizes:
        block = matrix[:, offset : offset + size * size].reshape(-1, size, size)
        offset += size * size
        assert np.allclose(block, np.swapaxes(block, 1, 2)) and np.all(np.linalg.eigvalsh(block) > 0)


def test_the_covariances_keep_a_small_axis_and_survive_a_constant_one():
    windows = np.random.default_rng(0).normal(size=(3, 100, 6)) * np.array([1000.0, 1000.0, 1000.0, 1.0, 1.0, 1.0])
    windows[:, :, 4] = 7.0  # a stuck axis
    covariance = S.shrunk_covariance(windows + 500.0)
    expected = np.var(windows, axis=1)
    assert np.allclose(np.diagonal(covariance, axis1=1, axis2=2), expected, rtol=1e-4, atol=1e-5)
    assert np.all(np.linalg.eigvalsh(covariance) > 0)


def test_the_riemann_pipeline_fits_the_tangent_space_on_the_training_taps_only(dataset, monkeypatch):
    fitted = []
    original = S.TangentSpace.fit
    monkeypatch.setattr(
        S.TangentSpace, "fit", lambda self, X, y=None: fitted.append(np.array(X)) or original(self, X, y)
    )
    data = data_for(dataset, model="riemann", time=True)
    train, test = S.make_folds(data.y, data.groups, 5, 0)[0]
    prediction = S.sklearn_fit_predict(data, {"C": 1.0}, train, test, 0, PLAN)
    assert prediction.shape == (len(test),)
    (rows,) = fitted
    assert np.array_equal(rows, data.covariances[0][train], equal_nan=True)


@pytest.mark.parametrize("sensors", ["microphone", "imu", "both"])
def test_a_riemann_unit_runs_and_finds_the_signal(sensors):
    dataset = make_dataset(missing_time=0.2)
    configuration = S.Configuration(("A", "B"), sensors, True, (4, 2), "riemann")
    result = S.evaluate_unit(dataset, S.Unit(configuration, 0, 0), PLAN)
    assert result["chosen_parameters"] in S.parameter_combinations("riemann", PLAN)
    assert result["accuracy"] > 1 / 8


def test_a_result_file_holds_the_scores(dataset):
    configuration = S.Configuration(("A", "B"), "both", True, (4, 2), "logreg")
    result = S.evaluate_unit(dataset, S.Unit(configuration, 0, 1), PLAN)
    matrix = np.array(result["confusion_matrix"])
    assert matrix.shape == (8, 8) and matrix.sum() == result["n_test"]
    assert result["accuracy"] == pytest.approx(np.trace(matrix) / matrix.sum())
    assert 0.0 <= result["balanced_accuracy"] <= 1.0
    assert result["chosen_parameters"] in S.parameter_combinations("logreg", PLAN)
    assert result["accuracy"] > 1 / 8  # the signal is weak but real
    assert json.loads(json.dumps(result)) == result


def test_missing_time_differences_are_imputed():
    dataset = make_dataset(missing_time=0.3)
    configuration = S.Configuration(("A", "B"), "microphone", True, (4, 2), "knn")
    result = S.evaluate_unit(dataset, S.Unit(configuration, 0, 0), PLAN)
    assert result["missing_time_fraction"] > 0.2
    assert 0.0 <= result["accuracy"] <= 1.0


def test_the_grid_follows_the_data(dataset):
    full = make_dataset(boards=("A", "B", "C"))
    configurations = configurations_of(full, [(4, 2)], list(S.MODELS))
    assert len(configurations) == 33 * len(S.MODELS)
    assert len({c.key for c in configurations}) == len(configurations)
    assert {c.boards for c in configurations} == {
        s for n in (1, 2, 3) for s in itertools.combinations(("A", "B", "C"), n)
    }
    assert all(len(c.boards) >= 2 for c in configurations if c.time_differences)
    assert len(configurations_of(full, [(4, 2), (8, 4), (16, 8)], ["knn"])) == 33 * 3
    without_imu = make_dataset(boards=("A", "B", "C"), imu=False)
    assert not any(c.uses_imu for c in configurations_of(without_imu, [(4, 2)], ["knn"]))
    without_times = make_dataset(boards=("A", "B", "C"), times=False)
    assert not any(c.time_differences for c in configurations_of(without_times, [(4, 2)], ["knn"]))
    quick = configurations_of(full, [(4, 2)], list(S.MODELS), quick=True)
    assert 0 < len(quick) < 33 * len(S.MODELS) and not any(c.sensors == "imu" for c in quick)


def cheap_units(dataset, plan=PLAN):
    configurations = configurations_of(dataset, [(4, 2)], CHEAP, quick=True)
    return S.build_units(configurations, plan, dataset)


def test_sharding_covers_each_unit_exactly_once(dataset):
    units = cheap_units(dataset)
    shuffled = list(reversed(units))
    for shards in (1, 2, 3, 7):
        parts = [S.shard_units(units, PLAN, k, shards) for k in range(shards)]
        keys = [u.key for part in parts for u in part]
        assert sorted(keys) == sorted(u.key for u in units)
        assert len(set(keys)) == len(units)
        assert max(map(len, parts)) - min(map(len, parts)) <= 1
        assert parts == [S.shard_units(shuffled, PLAN, k, shards) for k in range(shards)]  # the input order is free
    with pytest.raises(ValueError):
        S.shard_units(units, PLAN, 3, 3)


@pytest.mark.parametrize("test_session", ("first", "second"))
def test_cross_session_inner_folds_and_cnn_validation_use_only_training_taps(monkeypatch, test_session):
    dataset = make_dataset(sessions=("first", "second"), boards=("A",), imu=False, times=False)
    plan = S.Plan(outer_folds=1, inner_folds=2, seeds=(0, 1), quick=True, test_session=test_session)
    configuration = S.Configuration(("A",), "microphone", False, (4, 2), "cnn")
    units = S.build_units([configuration], plan, dataset)
    assert [unit.key for unit in units] == [
        f"{configuration.key}/seed{seed}-test-session-{test_session}" for seed in plan.seeds
    ]
    assert all(unit.fold is None for unit in units)
    training = set(np.flatnonzero(dataset.sessions != test_session))
    testing = set(np.flatnonzero(dataset.sessions == test_session))
    calls = []

    def learner(data, parameters, train, test, seed, plan):
        fit, validation = S.cnn_validation_split(data, train, seed)
        assert set(fit) | set(validation) == set(train)
        assert not set(dataset.point[fit]) & set(dataset.point[validation])
        assert set(train) <= training
        if set(test) != testing:
            assert set(train) | set(test) == training
            assert not set(dataset.point[train]) & set(dataset.point[test])
        calls.append((set(train), set(test)))
        return data.y[test]

    monkeypatch.setitem(S.LEARNERS, "cnn", learner)
    result = S.evaluate_unit(dataset, units[0], plan)
    assert calls[-1] == (training, testing)
    assert len(calls) == 1 + 2 * len(S.parameter_combinations("cnn", plan))
    assert result["test_session"] == test_session
    assert result["train_sessions"] == [name for name in ("first", "second") if name != test_session]
    assert (result["grouping"], result["inner_grouping"]) == ("session", "point")
    assert (result["fold"], result["outer_folds"], result["inner_folds"]) == (None, 0, 2)
    assert (result["n_train"], result["n_test"], result["accuracy"]) == (len(training), len(testing), 1.0)


def test_default_units_still_pool_sessions_and_group_the_same_point_across_them():
    dataset = make_dataset(sessions=("first", "second"), boards=("A",), imu=False, times=False)
    configuration = S.Configuration(("A",), "microphone", False, (4, 2), "knn")
    plan = S.Plan(outer_folds=3, seeds=(0,), quick=True)
    units = S.build_units([configuration], plan, dataset)
    assert [unit.key for unit in units] == [f"{configuration.key}/seed0-fold{fold}" for fold in range(3)]
    data = dataset.for_configuration(configuration)
    for train, test in S.make_folds(data.y, data.groups, 3, 0):
        assert not set(dataset.point[train]) & set(dataset.point[test])
        assert set(dataset.sessions[train]) == set(dataset.sessions[test]) == {"first", "second"}
    result = S.evaluate_unit(dataset, units[0], plan)
    assert "test_session" not in result
    assert result["train_sessions"] == result["test_sessions"] == ["first", "second"]
    assert result["grouping"] == "point"
    assert result["n_train"] + result["n_test"] == dataset.taps


def test_cross_session_allows_the_finest_grid_with_fixed_hyperparameters():
    dataset = make_dataset(sessions=("first", "second"), boards=("A",), imu=False, times=False)
    plan = S.Plan(seeds=(0,), quick=True, test_session="second")
    grid = S.build_grid(dataset, [(16, 8)], ["knn", *S.CNN_MODELS], sensors=("microphone",), test_session="second")
    assert [configuration.model for configuration in grid.configurations] == ["knn"]
    assert sum(grid.excluded.values()) == len(S.CNN_MODELS)
    (unit,) = S.build_units(grid.configurations, plan, dataset)
    result = S.evaluate_unit(dataset, unit, plan)
    assert result["inner_folds"] == 0
    assert result["chosen_parameters"] == S.parameter_combinations("knn", plan)[0]
    assert result["n_test"] == dataset.taps // 2


@pytest.fixture(scope="module")
def dataset_with_an_extra_board():
    first = make_dataset(boards=("A", "B", "C"), sessions=("first",))
    second = make_dataset(boards=("A", "B", "C", "D"), sessions=("second",), seed=1)
    keep = first.point >= 2  # two squares were only recorded in the second session
    first_raw = {key: values[keep] for key, values in first.raw.items()}
    return S.Dataset(*S.combine_recordings([(first_raw, first.labels), (second.raw, second.labels)]))


def test_default_fold_counts_and_taps_depend_on_the_boards(dataset_with_an_extra_board, monkeypatch):
    dataset = dataset_with_an_extra_board
    plan = S.Plan(inner_folds=0, seeds=(0,), quick=True)
    common = S.Configuration(("A", "B", "C"), "both", True, (16, 8), "knn")
    extra = S.Configuration(("A", "D"), "both", True, (16, 8), "knn")
    units = S.build_units([common, extra], plan, dataset)
    assert [unit.fold for unit in units if unit.configuration == common] == [0, 1, 2, 3]
    assert [unit.fold for unit in units if unit.configuration == extra] == [0, 1]
    rows_by_subset = {
        common.boards: set(range(dataset.taps)),
        extra.boards: set(np.flatnonzero(dataset.sessions == "second")),
    }

    def learner(data, parameters, train, test, seed, plan):
        assert set(train) | set(test) == rows_by_subset[data.configuration.boards]
        assert not set(train) & set(test)
        return data.y[test]

    monkeypatch.setitem(S.LEARNERS, "knn", learner)
    for configuration, sessions in [(common, ["first", "second"]), (extra, ["second"])]:
        unit = next(unit for unit in units if unit.configuration == configuration)
        assert unit.key == f"{configuration.key}/seed0-fold0"
        result = S.evaluate_unit(dataset, unit, plan)
        assert result["n_train"] + result["n_test"] == len(rows_by_subset[configuration.boards])
        assert result["train_sessions"] == result["test_sessions"] == sessions


@pytest.mark.parametrize("test_session", ("first", "second"))
def test_cross_session_excludes_the_extra_board_and_scores_unseen_zones(
    dataset_with_an_extra_board, test_session, monkeypatch, capsys
):
    dataset = dataset_with_an_extra_board
    plan = S.Plan(seeds=(0,), quick=True, test_session=test_session)
    grid = S.build_grid(
        dataset, [(16, 8)], ["knn"], sensors=("both",), time_options=(False,), test_session=test_session
    )
    remaining = configurations_of(dataset, [(16, 8)], ["knn"], sensors=("both",), time_options=(False,))
    assert len(remaining) == 15
    assert len(grid.configurations) == 7 and all("D" not in c.boards for c in grid.configurations)
    assert sum(grid.excluded.values()) == 8
    reason = "the training sessions" if test_session == "second" else "test session 'first'"
    assert all(f"no taps in {reason} have all boards" in message for message in grid.excluded)
    grid.check_complete()
    units = S.build_units(remaining, plan, dataset)
    assert len(units) == 7 and all("D" not in unit.configuration.boards for unit in units)
    unit = next(unit for unit in units if unit.configuration.boards == ("A", "B", "C"))
    result = S.evaluate_unit(dataset, unit, plan)
    test = np.flatnonzero(dataset.sessions == test_session)
    train = np.flatnonzero(dataset.sessions != test_session)
    assert result["n_train"] == len(train) and result["n_test"] == len(test)
    assert result["train_sessions"] == dataset.session_names(train) and result["test_sessions"] == [test_session]
    unseen = 4 if test_session == "second" else 0
    confusion = np.asarray(result["confusion_matrix"])
    assert result["unseen_test_taps"] == unseen
    assert confusion.sum() == len(test)
    if unseen:
        unseen_zones = dataset.zone_of_point((16, 8))[:2]
        assert confusion[unseen_zones].sum() == unseen
        assert not confusion.diagonal()[unseen_zones].any()

    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    arguments = ["--list", "--test-session", test_session, "--models", "knn", "--sensors", "both"]
    assert sweep_script().main(arguments) == 0
    assert f"no taps in {reason} have all boards" in capsys.readouterr().out


def test_test_session_command_line_checks_the_sessions_and_training_fraction(monkeypatch, capsys):
    script = sweep_script()
    dataset = make_dataset(sessions=("first", "second"), boards=("A",), imu=False, times=False)
    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    arguments = ["--list", "--test-session", "second", "--seeds", "2", "--sensors", "microphone", "--models", "knn"]
    assert script.main(arguments) == 0
    assert "units in the sweep: 2" in capsys.readouterr().out
    assert script.main([*arguments, "--test-session", "missing"]) == 2
    assert "Available sessions: first, second" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        script.main([*arguments, "--train-fractions", "1.0"])
    assert error.value.code == 2
    assert "--test-session and --train-fractions cannot be used together" in capsys.readouterr().err
    one_session = make_dataset(sessions=("second",), boards=("A",), imu=False, times=False)
    with pytest.raises(ValueError, match="no training taps"):
        one_session.session_split("second")


def test_condition_and_confidence_filters_preserve_ungraded_taps_and_original_metadata():
    dataset = make_dataset(boards=("A",), conditions=("finger", "knuckle", "none", "screwdriver_handle"))
    assert set(dataset.conditions) == {"finger", "knuckle", "screwdriver_handle"}
    filtered = S.Dataset(
        dataset.raw,
        dataset.labels,
        conditions=("knuckle",),
        condition_aliases={"finger": "knuckle"},
        min_confidence="medium",
    )
    expected = np.isin(dataset.raw["condition"], ["knuckle", "finger"]) & (dataset.raw["confidence"] != "low")
    assert filtered.taps == expected.sum()
    assert set(filtered.raw["condition"]) == {"finger", "knuckle"}
    assert set(filtered.conditions) == {"knuckle"}
    assert set(filtered.raw["confidence"]) == {"ungraded", "medium", "high"}
    assert len(filtered.pairs) < filtered.taps / 2
    with pytest.raises(ValueError, match="no training taps outside test condition"):
        filtered.held_out_split("condition", "knuckle")
    with pytest.raises(ValueError, match="no taps in test condition"):
        filtered.held_out_split("condition", "finger")


def test_held_out_condition_uses_grouped_training_and_scores_only_complete_test_pairs(monkeypatch):
    complete = make_dataset(boards=("A",), conditions=("knuckle", "screwdriver_handle"))
    raw = dict(complete.raw)
    available = np.ones(complete.taps, dtype=bool)
    available[complete.taps // 2] = False  # One of the test pairs loses a tap.
    raw["available_audio_A"] = available
    dataset = S.Dataset(raw, complete.labels)
    plan = S.Plan(seeds=(0,), inner_folds=2, quick=True, test_condition="screwdriver_handle")
    grid = S.build_grid(dataset, [(4, 2)], ["cnn"], sensors=("microphone",), test_condition=plan.test_condition)
    (unit,) = S.build_units(grid.configurations, plan, dataset)
    assert unit.key == "A-microphone-notime-4x2-cnn/seed0-test-condition-screwdriver_handle"
    first_test = dataset.taps // 2
    training = set(range(first_test))
    testing = set(range(first_test + 1, dataset.taps))

    def learner(data, parameters, train, test, seed, plan, *, return_scores=False):
        fit, validation = S.cnn_validation_split(data, train, seed)
        assert set(fit) | set(validation) == set(train) <= training
        assert not set(dataset.point[fit]) & set(dataset.point[validation])
        truth = data.y[test]
        if not return_scores:
            assert set(train) | set(test) == training
            assert not set(dataset.point[train]) & set(dataset.point[test])
            return truth
        assert set(train) == training and set(test) == testing
        classes = np.arange(data.n_zones)[::-1]
        other = (truth + 1) % data.n_zones
        correct_score = np.where(test % 2 == 0, 0.9, 0.4)
        scores = np.zeros((len(test), len(classes)))
        scores[np.arange(len(test)), len(classes) - 1 - truth] = correct_score
        scores[np.arange(len(test)), len(classes) - 1 - other] = 1 - correct_score
        return S.ScoredPrediction(classes[scores.argmax(axis=1)], classes, scores)

    monkeypatch.setitem(S.LEARNERS, "cnn", learner)
    result = S.evaluate_unit(dataset, unit, plan)
    assert result["test_condition"] == "screwdriver_handle"
    assert result["train_conditions"] == ["knuckle"] and result["test_conditions"] == ["screwdriver_handle"]
    assert (result["grouping"], result["inner_grouping"], result["inner_folds"]) == ("condition", "point", 2)
    assert result["n_train"] == len(training) and result["n_test"] == len(testing)
    assert result["n_double_tap_pairs"] == first_test // 2 - 1
    assert result["double_tap_accuracy"] == 1.0 and result["single_tap_accuracy_on_pairs"] == 0.5
    assert result["accuracy"] == pytest.approx((first_test / 2 - 1) / len(testing))


def test_condition_command_line_rejects_conflicting_options(monkeypatch, capsys):
    script = sweep_script()
    dataset = make_dataset(boards=("A",), conditions=("knuckle", "screwdriver_handle"))
    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    arguments = [
        "--list",
        "--test-condition",
        "screwdriver_handle",
        "--seeds",
        "2",
        "--models",
        "knn",
        "--sensors",
        "microphone",
    ]
    assert script.main(arguments) == 0
    assert "units in the sweep: 2" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        script.main([*arguments, "--test-session", "synthetic"])
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        script.main([*arguments, "--train-fractions", "0.5"])
    assert error.value.code == 2
    assert "--test-condition and --train-fractions cannot be used together" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--conditions", "knukle,screwdriver_handle", "unknown selected conditions: knukle"),
        ("--condition-alias", "knukle=knuckle", "unknown condition alias sources: knukle"),
    ],
)
def test_unknown_conditions_are_rejected(monkeypatch, capsys, option, value, message):
    script = sweep_script()
    dataset = make_dataset(boards=("A",), conditions=("knuckle", "screwdriver_handle"))
    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    assert script.main(["--list", option, value]) == 2
    assert message in capsys.readouterr().err


def test_taps_split_across_outer_folds_cannot_form_test_pairs(monkeypatch):
    dataset = make_dataset(boards=("A",), conditions=("knuckle",))
    even = np.arange(0, dataset.taps, 2)
    odd = even + 1
    monkeypatch.setattr(S, "make_folds", lambda *_: [(even, odd), (odd, even)])
    configuration = S.Configuration(("A",), "microphone", False, (16, 8), "knn")
    plan = S.Plan(outer_folds=2, inner_folds=0, seeds=(0,), quick=True)
    for unit in S.build_units([configuration], plan, dataset):
        result = S.evaluate_unit(dataset, unit, plan)
        assert result["n_double_tap_pairs"] == 0
        assert result["double_tap_accuracy"] is None
        assert result["double_tap_skip_reason"] == "no complete pairs in the test set"


@pytest.mark.parametrize(("model", "classes"), [("logreg", [0, 3, 7]), ("linsvm", [0, 3, 7]), ("linsvm", [2, 7])])
def test_sklearn_class_scores_match_the_predictions(dataset, model, classes):
    data = data_for(dataset, model=model)
    train, test = S.make_folds(data.y, data.groups, 3, 0)[0]
    train = train[np.isin(data.y[train], classes)]
    scored = S.sklearn_fit_predict(data, {"C": 1.0}, train, test, 0, PLAN, return_scores=True)
    np.testing.assert_array_equal(scored.classes, classes)
    assert scored.scores.shape == (len(test), len(classes))
    assert len(np.unique(scored.labels)) > 1
    np.testing.assert_array_equal(scored.classes[scored.scores.argmax(axis=1)], scored.labels)
    if model == "logreg":
        np.testing.assert_allclose(scored.scores.sum(axis=1), 1)


def test_a_restart_skips_the_existing_results(dataset, tmp_path):
    units = cheap_units(dataset)
    first = S.run(dataset, units, PLAN, tmp_path, log=lambda _: None)
    assert (first.done, first.skipped, first.failed) == (len(units), 0, [])
    files = {p: p.stat().st_mtime_ns for p in tmp_path.glob("*/*.json")}
    assert len(files) == len(units)
    second = S.run(dataset, units, PLAN, tmp_path, log=lambda _: None)
    assert (second.done, second.skipped) == (0, len(units))
    assert files == {p: p.stat().st_mtime_ns for p in tmp_path.glob("*/*.json")}
    removed = units[3].path(tmp_path)
    removed.unlink()
    third = S.run(dataset, units, PLAN, tmp_path, log=lambda _: None)
    assert (third.done, third.skipped) == (1, len(units) - 1)
    assert removed.exists()
    assert not list(tmp_path.glob("*/.*.part"))  # no half-written file stays


def test_resume_and_listing_reject_different_tap_selection(tmp_path, monkeypatch, capsys):
    script = sweep_script()
    dataset = make_dataset(boards=("A",), conditions=("knuckle", "finger", "screwdriver_handle"))
    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    arguments = [
        "--test-condition",
        "knuckle",
        "--seeds",
        "1",
        "--sensors",
        "microphone",
        "--models",
        "knn",
        "--output",
        str(tmp_path),
    ]
    assert script.main(arguments) == 0
    (result,) = tmp_path.glob("*/*.json")
    original = result.read_bytes()
    for changed in (
        ["--condition-alias", "finger=knuckle"],
        ["--min-confidence", "high"],
        ["--conditions", "knuckle,finger"],
    ):
        for mode in ([], ["--list"]):
            assert script.main([*arguments, *changed, *mode]) == 2
            assert "tap selection mismatch" in capsys.readouterr().err
            assert result.read_bytes() == original
    # Even a different model cannot add incompatible results to the folder.
    arguments[arguments.index("knn")] = "logreg"
    assert script.main([*arguments, "--min-confidence", "high"]) == 2
    assert "tap selection mismatch" in capsys.readouterr().err
    assert list(tmp_path.glob("*/*.json")) == [result]


def test_resume_treats_missing_tap_selection_as_default(dataset, tmp_path):
    (unit, other) = cheap_units(dataset)[:2]
    S.write_result(unit.path(tmp_path), {"accuracy": 1.0, "confusion_matrix": [[1]], "dataset": {"taps": 256}})
    assert S.pending_units([unit, other], tmp_path, tap_selection=dataset.tap_selection) == ([other], 1)


@pytest.mark.parametrize("quick", [[], ["--quick"]])
def test_cnn_grid_options_and_resume(quick, dataset, tmp_path, monkeypatch, capsys):
    script = sweep_script()
    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    monkeypatch.setitem(S.LEARNERS, "cnn", lambda data, parameters, train, test, seed, plan: data.y[test])
    options = ["--cnn-widths", "1.5,2", "--cnn-learning-rates", "0.003,0.01"]
    plan = script.plan_from(script.parse_arguments([*quick, *options]))
    expected = {"width": [1.5, 2.0], "learning_rate": [0.003, 0.01]}
    for model in S.CNN_MODELS:
        assert S.parameter_combinations(model, plan) == S.expand_grid(expected)
    for option in ("--cnn-widths", "--cnn-learning-rates"):
        for invalid in ("0", "-1", "nan", "inf", "1,", "word"):
            with pytest.raises(SystemExit):
                script.parse_arguments([option, invalid])
    capsys.readouterr()

    arguments = [
        *quick,
        "--units-per-worker",
        "0",
        "--boards",
        "A",
        "--seeds",
        "1",
        "--sensors",
        "microphone",
        "--output",
        str(tmp_path),
    ]
    assert script.main([*arguments, "--models", "knn", *options]) == 0
    assert script.main([*arguments, "--models", "knn", "--list"]) == 0
    arguments += ["--models", "cnn"]
    assert script.main([*arguments, *options]) == 0
    results = list(tmp_path.glob("*-cnn/*.json"))
    assert results and all(path.parent.name.startswith("A-") for path in results)
    for path in results:
        assert S.read_result(path)["cnn_grid"] == expected
    assert script.main([*arguments, *options, "--list"]) == 0
    for mode in ([], ["--list"]):
        assert script.main([*arguments, *mode]) == 2
        assert "CNN grid mismatch" in capsys.readouterr().err
    for path in results:
        legacy = S.read_result(path)
        del legacy["cnn_grid"]
        S.write_result(path, legacy)
    assert script.main([*arguments, "--list"]) == 0
    assert script.main([*arguments, *options, "--list"]) == 2
    assert "CNN grid mismatch" in capsys.readouterr().err


def test_resume_checks_the_cnn_backend(tmp_path, dataset, monkeypatch, capsys):
    script = sweep_script()
    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    monkeypatch.setitem(S.LEARNERS, "cnn", lambda data, parameters, train, test, seed, plan: data.y[test])
    arguments = [
        "--models",
        "cnn",
        "--boards",
        "A",
        "--sensors",
        "microphone",
        "--seeds",
        "1",
        "--units-per-worker",
        "0",
        "--output",
        str(tmp_path),
    ]
    assert script.main(arguments) == 0
    paths = list(tmp_path.glob("*/*.json"))
    assert paths and all(S.read_result(path)["cnn_backend"] == "torch" for path in paths)
    for mode in ([], ["--list"]):
        assert script.main([*arguments, "--cnn-backend", "keras", *mode]) == 2
        assert "CNN backend mismatch" in capsys.readouterr().err
    for path in paths:
        result = S.read_result(path)
        del result["cnn_backend"]
        S.write_result(path, result)
    assert script.main([*arguments, "--cnn-backend", "keras"]) == 0
    assert script.main([*arguments, "--list"]) == 2
    assert "Recorded keras, requested torch" in capsys.readouterr().err


def test_the_command_line_requires_torch_only_to_run_torch_cnn_units(tmp_path, dataset, monkeypatch, capsys):
    script = sweep_script()
    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    monkeypatch.setattr(S, "find_spec", lambda _: None)
    arguments = ["--boards", "A", "--sensors", "microphone", "--seeds", "1", "--output", str(tmp_path)]
    assert script.main([*arguments, "--models", "cnn", "--list"]) == 0
    assert script.main([*arguments, "--models", "knn"]) == 0
    assert script.main([*arguments, "--models", "cnn"]) == 2
    assert "uv sync --extra cpu" in capsys.readouterr().err


@pytest.mark.parametrize("zones", [(4, 2), (16, 8)])
def test_extra_conditions_keep_each_primary_fold_and_join_only_at_training_points(zones, monkeypatch):
    raw_dataset = make_dataset(boards=("A",), conditions=("handle", "finger"))
    raw = dict(raw_dataset.raw, tap_id=np.arange(raw_dataset.taps))
    raw["available_audio_A"] = np.ones(raw_dataset.taps, dtype=bool)
    raw["available_audio_A"][::4] = False  # Some extra taps lack the selected board.
    options = {"conditions": ("knuckle",), "condition_aliases": {"finger": "knuckle", "handle": "extra"}}
    primary = S.Dataset(raw, raw_dataset.labels, **options)
    expanded = S.Dataset(raw, raw_dataset.labels, **options, train_extra_conditions=("extra",))
    calls = []

    def learner(data, parameters, train, test, seed, plan, *, return_scores=False):
        calls.append((train, test))
        return S.ScoredPrediction(data.y[test], None, None) if return_scores else data.y[test]

    monkeypatch.setitem(S.LEARNERS, "knn", learner)
    configuration = S.Configuration(("A",), "microphone", False, zones, "knn")
    units = S.build_units([configuration], PLAN, primary)
    assert units == S.build_units([configuration], PLAN, expanded)
    for unit in units:
        S.evaluate_unit(primary, unit, PLAN)
        baseline = calls[:]
        calls.clear()
        result = S.evaluate_unit(expanded, unit, PLAN)
        outer_test = calls[-1][1]
        eligible = np.flatnonzero(~expanded.primary & expanded.raw["available_audio_A"])
        assert len(baseline) == len(calls)
        for (old_train, old_test), (train, test) in zip(baseline, calls):
            main = expanded.primary[train]
            np.testing.assert_array_equal(primary.raw["tap_id"][old_train], expanded.raw["tap_id"][train[main]])
            np.testing.assert_array_equal(primary.raw["tap_id"][old_test], expanded.raw["tap_id"][test])
            allowed = set(expanded.point[train[main]]) - set(expanded.point[np.r_[outer_test, test]])
            assert set(train[~main]) == {row for row in eligible if expanded.point[row] in allowed}
        outer_train = calls[-1][0]
        outer_extra = outer_train[~expanded.primary[outer_train]]
        assert not np.isin(expanded.point[outer_extra], expanded.point[outer_test]).any()
        calls.clear()
        assert result["test_conditions"] == ["knuckle"]
        assert result["train_conditions"] == sorted(set(expanded.conditions[outer_train]))
        assert result["dataset"]["train_extra_conditions"] == ["extra"]


def test_extra_conditions_are_exclusive_and_checked_on_resume(tmp_path, monkeypatch, capsys):
    script = sweep_script()
    dataset = make_dataset(boards=("A",), conditions=("knuckle", "handle"))
    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    extra = ["--train-extra-conditions", "handle"]
    for holdout in ("--test-session", "--test-condition"):
        with pytest.raises(SystemExit):
            script.parse_arguments([*extra, holdout, "knuckle"])
    with pytest.raises(ValueError, match="distinct"):
        S.Dataset(dataset.raw, dataset.labels, conditions=("handle",), train_extra_conditions=("handle",))
    arguments = [
        "--quick",
        "--models",
        "knn",
        "--conditions",
        "knuckle",
        "--sensors",
        "microphone",
        "--output",
        str(tmp_path),
    ]
    assert script.main([*arguments, *extra]) == 0
    assert script.main([*arguments, "--list"]) == 2
    assert "tap selection mismatch" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["session", "condition"])
def test_library_rejects_training_extra_conditions_with_a_holdout(kind):
    complete = make_dataset(boards=("A",), conditions=("knuckle", "handle"))
    dataset = S.Dataset(complete.raw, complete.labels, conditions=("knuckle",), train_extra_conditions=("handle",))
    holdout = {f"test_{kind}": "synthetic" if kind == "session" else "knuckle"}
    configuration = S.Configuration(("A",), "microphone", False, (4, 2), "knn")
    plan = S.Plan(**holdout)
    message = rf"--train-extra-conditions and --test-{kind} cannot be used together"
    with pytest.raises(ValueError, match=message):
        S.build_grid(dataset, [(4, 2)], ["knn"], **holdout)
    with pytest.raises(ValueError, match=message):
        S.build_units([configuration], plan, dataset)
    with pytest.raises(ValueError, match=message):
        S.evaluate_unit(dataset, S.Unit(configuration, 0, None, **holdout), plan)


@pytest.mark.parametrize("mode", [["--list"], ["--stop-after", "0"]])
def test_one_warning_for_tap_grouped_grids_with_training_extras(mode, tmp_path, monkeypatch, capsys):
    script = sweep_script()
    dataset = make_dataset(boards=("A", "B"), conditions=("knuckle", "handle"))
    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    arguments = [
        *mode,
        "--zones",
        "4x2,16x8",
        "--models",
        "knn",
        "--conditions",
        "knuckle",
        "--sensors",
        "microphone",
        "--output",
        str(tmp_path),
    ]
    assert script.main(arguments) == 0
    assert capsys.readouterr().err == ""
    assert script.main([*arguments, "--train-extra-conditions", "handle"]) == 0
    (warning,) = capsys.readouterr().err.splitlines()
    assert "16x8" in warning and "4x2" not in warning and "--train-extra-conditions" in warning


def test_the_command_line_rejects_an_unknown_board_subset(dataset, monkeypatch, capsys):
    monkeypatch.setattr(S, "load_raw", lambda _: (dataset.raw, dataset.labels))
    assert sweep_script().main(["--boards", "AB,ACD", "--list"]) == 2
    assert "unknown board subsets: ACD" in capsys.readouterr().err


def test_a_stopped_run_continues_where_it_stopped(dataset, tmp_path):
    units = cheap_units(dataset)
    stopped = S.run(dataset, units, PLAN, tmp_path, stop_after=0.0, log=lambda _: None)
    assert (stopped.done, stopped.not_started) == (0, len(units))
    assert not list(tmp_path.glob("*/*.json"))
    S.run(dataset, units[:5], PLAN, tmp_path, log=lambda _: None)
    resumed = S.run(dataset, units, PLAN, tmp_path, log=lambda _: None)
    assert (resumed.done, resumed.skipped) == (len(units) - 5, 5)


def test_a_failed_unit_leaves_no_file_and_the_others_run(dataset, tmp_path, monkeypatch):
    def broken(data, parameters, train, test, seed, plan):
        raise RuntimeError("broken on purpose")

    monkeypatch.setitem(S.LEARNERS, "logreg", broken)
    units = cheap_units(dataset)
    report = S.run(dataset, units, PLAN, tmp_path, log=lambda _: None)
    failed = [u for u in units if u.configuration.model == "logreg"]
    assert sorted(report.failed) == sorted(u.key for u in failed)
    assert report.done == len(units) - len(failed)
    assert not any(u.path(tmp_path).exists() for u in failed)


def test_workers_give_the_same_results_as_one_process(dataset, tmp_path):
    units = cheap_units(dataset)[:12]
    S.run(dataset, units, PLAN, tmp_path / "one", workers=1, log=lambda _: None)
    report = S.run(dataset, units, PLAN, tmp_path / "two", workers=2, log=lambda _: None)
    assert report.done == len(units) and not report.failed
    for unit in units:
        one = json.loads(unit.path(tmp_path / "one").read_text())
        two = json.loads(unit.path(tmp_path / "two").read_text())
        assert one["confusion_matrix"] == two["confusion_matrix"]
        assert one["chosen_parameters"] == two["chosen_parameters"]


@pytest.mark.parametrize(("workers", "units_per_worker"), [(2, 1), (1, 2)])
def test_only_cnn_workers_restart(dataset, tmp_path, monkeypatch, workers, units_per_worker):
    monkeypatch.setattr(S, "_work", record_worker_process)
    fast = cheap_units(dataset)[:6]
    cnn = [
        S.Unit(S.Configuration(("A",), "microphone", False, (4, 2), model), seed, 0)
        for model in S.CNN_MODELS
        for seed in range(2)
    ]
    logs = []
    report = S.run(
        dataset,
        cnn + fast,
        PLAN,
        tmp_path,
        workers=workers,
        units_per_worker=units_per_worker,
        log=logs.append,
        log_every=1,
    )
    assert (report.done, report.failed, report.not_started) == (len(fast + cnn), [], 0)
    assert all(any(unit.key in line for unit in fast) for line in logs[1 : 1 + len(fast)])
    assert logs[1 + len(fast)].startswith(f"[{len(fast) + 1}/{len(fast + cnn)}]")
    fast_processes = {S.read_result(unit.path(tmp_path))["process_id"] for unit in fast}
    cnn_processes = [S.read_result(unit.path(tmp_path))["process_id"] for unit in cnn]
    assert 1 <= len(fast_processes) <= workers
    assert len(set(cnn_processes)) == len(cnn) // units_per_worker
    assert not fast_processes & set(cnn_processes)


def test_worker_phases_share_the_job_deadline(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(S, "_work", record_worker_process)
    fast = cheap_units(dataset)[0]
    cnn = S.Unit(S.Configuration(("A",), "microphone", False, (4, 2), "cnn"), 0, 0)
    clock = SimpleNamespace(now=10)
    monkeypatch.setattr(
        S, "time", SimpleNamespace(time=lambda: clock.now, monotonic=time.monotonic, perf_counter=time.perf_counter)
    )

    def log(message):
        if message.startswith("[1/2]"):
            clock.now = 12

    report = S.run(dataset, [cnn, fast], PLAN, tmp_path, started_at=9, stop_after=3, log=log, log_every=1)
    assert (report.done, report.not_started) == (1, 1)
    assert fast.path(tmp_path).exists()
    assert not cnn.path(tmp_path).exists()


def test_features_have_the_documented_shape():
    generator = np.random.default_rng(0)
    audio = audio_features(generator.normal(0, 100, (5, 800)))
    imu = imu_features(generator.normal(0, 1, (5, 100, 6)))
    assert audio.shape == (5, AUDIO_FEATURES) and np.isfinite(audio).all()
    assert imu.shape == (5, IMU_FEATURES) and np.isfinite(imu).all()


def test_the_finest_grid_has_two_outer_folds_and_no_inner_selection(dataset):
    configuration = S.Configuration(("A", "B"), "microphone", False, (16, 8), "knn")
    units = S.build_units([configuration], PLAN, dataset)
    assert len(units) == 2 * len(PLAN.seeds)  # 2 taps per point: 2 folds
    result = S.evaluate_unit(dataset, units[0], PLAN)
    assert result["grouping"] == "tap" and result["outer_folds"] == 2
    assert result["inner_folds"] == 0 and result["inner_accuracy"] is None
    assert result["unseen_test_taps"] == 0 and result["n_test"] == 128
    assert np.array(result["confusion_matrix"]).shape == (128, 128)


def test_the_cnn_is_left_out_of_the_grid_with_one_point_per_zone():
    full = make_dataset(boards=("A", "B"))
    grid = S.build_grid(full, [(4, 2), (16, 8)], list(S.MODELS))
    assert not any(c.model == "cnn" and c.zones == (16, 8) for c in grid.configurations)
    assert any(c.model == "cnn" and c.zones == (4, 2) for c in grid.configurations)
    assert any(c.model == "knn" and c.zones == (16, 8) for c in grid.configurations)
    ((reason, count),) = grid.excluded.items()
    assert "16x8" in reason and "validation" in reason
    assert count == len(S.CNN_MODELS) * (3 * 3 + 3)  # every CNN model is excluded on this grid


def test_a_requested_sensor_that_the_data_lacks_is_reported():
    without_imu = make_dataset(boards=("A", "B"), imu=False)
    grid = S.build_grid(without_imu, [(4, 2)], ["knn"])
    assert not any(c.uses_imu for c in grid.configurations)
    assert any("IMU windows" in reason for reason in grid.missing)
    with pytest.raises(S.MissingDataError, match="IMU windows"):
        grid.check_complete()
    assert S.build_grid(without_imu, [(4, 2)], ["knn"], sensors=("microphone",)).missing == {}
    without_times = make_dataset(boards=("A", "B"), times=False)
    grid = S.build_grid(without_times, [(4, 2)], ["knn"])
    assert any("onset times" in reason for reason in grid.missing)
    assert S.build_grid(without_times, [(4, 2)], ["knn"], time_options=(False,)).missing == {}


def sweep_script():
    specification = importlib.util.spec_from_file_location(
        "sweep_script", Path(__file__).resolve().parents[1] / "scripts" / "sweep.py"
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_the_command_line_stops_on_missing_sensors_and_lists_them(monkeypatch, capsys):
    module = sweep_script()
    dataset = make_dataset(boards=("A", "B"), imu=False)
    monkeypatch.setattr(module.S, "load_raw", lambda source: (dataset.raw, dataset.labels))
    assert module.main(["--data", "x", "--models", "knn", "--output", "unused"]) == 2
    assert "IMU windows" in capsys.readouterr().err
    assert module.main(["--data", "x", "--models", "knn", "--output", "unused", "--list"]) == 0
    assert "left out because the data lacks them" in capsys.readouterr().out


def test_the_zone_rule_matches_the_dataset_module():
    from touchwood import dataset as dataset_module

    labels = [f"p{c:02d}_{r:02d}" for c in range(16) for r in range(8)]
    for zones in ((2, 1), (4, 2), (8, 4), (16, 8)):
        for label in labels:
            assert S.zone_of_label(label, S.POINT_GRID, zones) == dataset_module.point_zone(label, S.POINT_GRID, zones)


def test_a_worker_does_not_import_tensorflow():
    code = "import sys, touchwood.sweep; print(sorted(m for m in ('tensorflow', 'keras') if m in sys.modules))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


@pytest.mark.parametrize(("model", "backend"), [("knn", "torch"), ("cnn_hybrid_aug", "torch"), ("cnn", "keras")])
def test_a_worker_loads_only_the_backend_it_needs(tmp_path, model, backend):
    code = """
import sys
from pathlib import Path
from touchwood import sweep as S

dataset = S.Dataset(*S.load_raw("synthetic"))
model, backend = sys.argv[2:4]
configuration = S.Configuration(("A",), "microphone", False, (4, 2), model)
S._initialise_worker(dataset, S.Plan(inner_folds=0, cnn_epochs=1, cnn_backend=backend), Path(sys.argv[1]))
_, _, error = S._work(S.Unit(configuration, 0, 0))
assert error is None, error
uses_torch = model in S.CNN_MODELS and backend == "torch"
uses_keras = model in S.CNN_MODELS and backend == "keras"
assert ("torch" in sys.modules) == uses_torch
assert ("tensorflow" in sys.modules) == uses_keras
assert ("keras" in sys.modules) == uses_keras
if uses_torch:
    torch = sys.modules["torch"]
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
"""
    done = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), model, backend], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_the_stop_timer_counts_from_the_start_of_the_job(dataset, tmp_path):
    units = cheap_units(dataset)
    late = S.run(dataset, units, PLAN, tmp_path, stop_after=10.0, started_at=time.time() - 100.0, log=lambda _: None)
    assert (late.done, late.not_started) == (0, len(units))
    early = S.run(dataset, units[:3], PLAN, tmp_path, stop_after=1000.0, started_at=time.time(), log=lambda _: None)
    assert early.done == 3


def test_a_partial_or_corrupt_result_file_is_run_again(dataset, tmp_path):
    units = cheap_units(dataset)[:4]
    S.run(dataset, units, PLAN, tmp_path, log=lambda _: None)
    units[0].path(tmp_path).write_text('{"accuracy": 0.5, "confusion_ma')  # cut in the middle
    units[1].path(tmp_path).write_text("")
    units[2].path(tmp_path).write_text("[1, 2]")
    todo, done = S.pending_units(units, tmp_path)
    assert (len(todo), done) == (3, 1)
    assert S.measured_unit_seconds(tmp_path)  # tolerates the bad files
    report = S.run(dataset, units, PLAN, tmp_path, log=lambda _: None)
    assert (report.done, report.skipped) == (3, 1)
    assert all(S.read_result(u.path(tmp_path)) is not None for u in units)


def test_a_result_is_written_to_the_disk_before_the_rename(tmp_path, monkeypatch):
    synchronised = []
    monkeypatch.setattr(os, "fsync", lambda descriptor: synchronised.append(descriptor))
    path = tmp_path / "unit" / "result.json"
    S.write_result(path, {"accuracy": 1.0, "confusion_matrix": [[1]]})
    assert synchronised  # at least the file, and the folder if the system allows it
    assert S.read_result(path) == {"accuracy": 1.0, "confusion_matrix": [[1]]}


def test_labels_that_are_not_tap_points_are_dropped():
    from touchwood.sweep import keep_tap_points

    labels = ["p00_00", "pilot_corners", "p01_00", "noise_silence"]
    raw = {
        "y": np.array([0, 1, 2, 1, 3, 0]),
        "audio_A": np.arange(6 * 4).reshape(6, 4),
        "group": np.repeat(("first", "second"), 3),
        "fs": 16_000,
    }
    out, kept = keep_tap_points(raw, labels)
    assert kept == ["p00_00", "p01_00"]
    assert out["y"].tolist() == [0, 1, 0]
    assert out["audio_A"][:, 0].tolist() == [0, 8, 20]
    assert out["group"].tolist() == ["first", "first", "second"]
    assert out["fs"] == 16_000


def test_data_without_tap_points_is_an_error():
    import pytest

    from touchwood.sweep import keep_tap_points

    with pytest.raises(ValueError, match="no tap-point labels"):
        keep_tap_points({"y": np.array([0, 0])}, ["sequence_all_2taps_rowmajor"])


def test_no_taps_left_is_an_error():
    import pytest

    from touchwood.sweep import keep_tap_points

    with pytest.raises(ValueError, match="no taps"):
        keep_tap_points({"y": np.array([], dtype=int)}, ["p00_00", "noise_silence"])
    with pytest.raises(ValueError, match="no taps"):
        keep_tap_points({"y": np.array([], dtype=int)}, ["p00_00"])


def test_a_zero_shift_gives_the_input_of_the_plain_cnn(dataset):
    wide = margined(dataset)
    train = np.arange(0, dataset.taps, 2)
    plain = S.cnn_inputs(data_for(dataset, model="cnn", time=True), train)
    data = data_for(wide, model="cnn_aug", time=True)
    centred = S.cnn_inputs(data, train)
    rows = np.arange(10)
    zero = {k: np.zeros(len(rows), dtype=int) for k in ("audio_A", "audio_B", "imu_A", "imu_B")}
    cropped = S.cnn_model_inputs(S.crop_windows(wide.raw, data.configuration, rows, zero), data.configuration, 1.0)
    reference = S.cnn_model_inputs(S.crop_windows(dataset.raw, data.configuration, rows), data.configuration, 1.0)
    assert set(plain) == set(centred)
    for key in plain:
        assert np.array_equal(plain[key], centred[key]), key
    for key in reference:
        assert np.array_equal(reference[key], cropped[key]), key


def test_the_shift_stays_inside_the_margin():
    raw = {"audio_A": np.tile(np.arange(800 + 64), (3, 1)), "imu_A": np.tile(np.arange(104)[:, None], (3, 1, 6))}
    configuration = S.Configuration(("A",), "both", False, (4, 2), "cnn_aug")
    shifts = {"audio_A": np.array([-32, 0, 99]), "imu_A": np.array([-2, 1, -9])}
    windows = S.crop_windows(raw, configuration, np.arange(3), shifts)
    assert windows["audio_A"].shape == (3, 800) and windows["imu_A"].shape == (3, 100, 6)
    assert list(windows["audio_A"][:, 0]) == [0, 32, 64]
    assert list(windows["imu_A"][:, 0, 0]) == [0, 3, 0]


def test_augmented_batches_change_only_with_the_seed(dataset):
    data = data_for(margined(dataset), model="cnn_aug", time=True)
    train, rows = np.arange(dataset.taps), np.arange(16)
    first = S.augment_cnn_inputs(data, train, rows, np.random.default_rng(3))
    again = S.augment_cnn_inputs(data, train, rows, np.random.default_rng(3))
    other = S.augment_cnn_inputs(data, train, rows, np.random.default_rng(4))
    centred = S.cnn_inputs(data, train)
    for key in first:
        assert first[key].shape == centred[key][rows].shape, key
        assert np.array_equal(first[key], again[key]), key
        assert not np.array_equal(first[key], other[key]), key
        assert not np.array_equal(first[key], centred[key][rows]), key


def test_the_imu_gain_keeps_the_window_mean(dataset):
    data = data_for(margined(dataset, imu_margin=0), model="cnn_aug", sensors="imu")
    train, rows = np.arange(dataset.taps), np.arange(32)
    offset = {k: np.array(v) for k, v in data.dataset.raw.items()}
    offset["imu_A"] = offset["imu_A"] + 1000.0  # gravity on every axis
    data = S.Dataset(offset, dataset.labels).for_configuration(data.configuration)
    centred = S.cnn_inputs(data, train)["imu_A"][rows]
    batch = S.augment_cnn_inputs(data, train, rows, np.random.default_rng(0))["imu_A"]
    assert np.allclose(batch.mean(axis=2), centred.mean(axis=2), atol=0.05 * centred.std(axis=2).max())


def test_the_augmentation_draws_shifts_inside_each_margin(dataset, monkeypatch):
    drawn = []
    original = S.crop_windows
    monkeypatch.setattr(S, "crop_windows", lambda *a: drawn.append(a[3]) or original(*a))
    data = data_for(margined(dataset), model="cnn_aug", sensors="both")
    S.augment_cnn_inputs(data, np.arange(dataset.taps), np.arange(dataset.taps), np.random.default_rng(0))
    ((shifts,),) = [drawn]
    for key, margin in (("audio_A", S.AUGMENT_AUDIO_SHIFT_SAMPLES), ("imu_A", S.AUGMENT_IMU_SHIFT_SAMPLES)):
        assert shifts[key].min() == -margin and shifts[key].max() == margin, key


def test_the_imu_noise_follows_the_level_of_each_axis(dataset, monkeypatch):
    monkeypatch.setattr(S, "AUGMENT_FORCE_DB", 0.0)
    monkeypatch.setattr(S, "AUGMENT_BOARD_GAIN_DB", 0.0)
    raw = {k: np.array(v) for k, v in dataset.raw.items()}
    raw["imu_A"] = raw["imu_A"] * np.array([1000.0, 1000.0, 1000.0, 1.0, 1.0, 1.0])  # loud and quiet axes
    data = S.Dataset(raw, dataset.labels).for_configuration(S.Configuration(("A",), "imu", False, (4, 2), "cnn_aug"))
    train, rows = np.arange(dataset.taps), np.arange(64)
    centred = S.cnn_inputs(data, train)["imu_A"][rows]
    batch = S.augment_cnn_inputs(data, train, rows, np.random.default_rng(0))["imu_A"]
    signal = np.sqrt(np.mean((centred - centred.mean(axis=2, keepdims=True)) ** 2, axis=2))
    noise = np.sqrt(np.mean((batch - centred) ** 2, axis=2))
    ratio = noise / signal  # one value per tap and axis: 20 to 40 dB below the signal
    low, high = (10.0 ** (-db / 20.0) for db in reversed(S.AUGMENT_NOISE_SNR_DB))
    assert np.all(ratio > 0.7 * low) and np.all(ratio < 1.3 * high)


def test_the_time_jitter_is_in_milliseconds(dataset):
    data = data_for(margined(dataset), model="cnn_aug", time=True)
    train = rows = np.arange(dataset.taps)
    scaled, std = S.scaled_time(data, train)
    batch = S.augment_cnn_inputs(data, train, rows, np.random.default_rng(0))
    jitter_ms = (batch["time"] - scaled[rows]) * std
    assert np.allclose(jitter_ms.std(axis=0), S.AUGMENT_TIME_JITTER_MS, rtol=0.15)


def test_the_cnn_fit_taps_cover_every_zone_of_a_reduced_training_set(dataset):
    data = data_for(dataset, zones=(8, 4), model="cnn", sensors="microphone")
    repaired = 0
    for seed in (0, 1, 2):
        for fold, (train, _) in enumerate(S.make_folds(data.y, data.groups, 5, seed)):
            subset = S.training_subset(data, train, seed, fold, 0.5)
            fit_rows, validation_rows = S.cnn_validation_split(data, subset, seed)
            assert set(data.y[fit_rows]) == set(data.y[subset])
            assert len(validation_rows) and not set(fit_rows) & set(validation_rows)
            assert set(fit_rows) | set(validation_rows) == set(subset)
            plain_fit, _ = S.inner_folds(data.y, data.groups, subset, S.CNN_VALIDATION_FOLDS, seed)[0]
            repaired += set(data.y[plain_fit]) != set(data.y[subset])
    assert repaired  # the plain split loses a zone in some units: the test covers the repair


def test_combining_sessions_fills_a_missing_window_start_time_with_nan():
    def session(boards, count):
        raw = {"y": np.zeros(count, dtype=int), "group": np.full(count, "-".join(boards))}
        for board in boards:
            raw[f"audio_{board}"] = np.zeros((count, 4))
            raw[f"t_{board}"] = np.arange(count, dtype=float)
            raw[f"ws_{board}"] = np.arange(count, dtype=float) - 5.0
        return raw, ["p00_00"]

    raw, _ = S.combine_recordings([session(("A",), 3), session(("A", "D"), 2)])
    assert np.isnan(raw["t_D"][:3]).all() and np.isnan(raw["ws_D"][:3]).all()
    assert raw["ws_D"][3:] == pytest.approx([-5.0, -4.0])
    assert raw["ws_A"].tolist() == [-5.0, -4.0, -3.0, -5.0, -4.0]
