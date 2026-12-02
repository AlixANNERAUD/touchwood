"""Folds, nested cross-validation, restart and sharding of the sweep."""

import importlib.util
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from sweep_data import configurations_of, make_dataset, margined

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
    assert len(configurations) == 33 * 6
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
    assert 0 < len(quick) < 33 * 6 and not any(c.sensors == "imu" for c in quick)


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
    assert count == 2 * (3 * 3 + 3)  # both CNN models are excluded on this grid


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


def test_the_command_line_stops_on_missing_sensors_and_lists_them(monkeypatch, capsys):
    script = importlib.util.spec_from_file_location(
        "sweep_script", Path(__file__).resolve().parents[1] / "scripts" / "sweep.py"
    )
    module = importlib.util.module_from_spec(script)
    script.loader.exec_module(module)
    dataset = make_dataset(boards=("A", "B"), imu=False)
    monkeypatch.setattr(module.S, "load_raw", lambda source: (dataset.raw, dataset.labels))
    assert module.main(["--data", "x", "--models", "knn", "--output", "unused"]) == 2
    assert "IMU windows" in capsys.readouterr().err
    assert module.main(["--data", "x", "--models", "knn", "--output", "unused", "--list"]) == 0
    assert "left out because the data lacks them" in capsys.readouterr().out


def test_the_zone_rule_and_the_constants_match_the_dataset_module():
    from touchwood import dataset as dataset_module
    from touchwood import features
    from touchwood import model as model_module

    assert features.AUDIO_RATE_HZ == dataset_module.FS
    assert features.IMU_AXES == model_module.IMU_AXES
    labels = [f"p{c:02d}_{r:02d}" for c in range(16) for r in range(8)]
    for zones in ((2, 1), (4, 2), (8, 4), (16, 8)):
        for label in labels:
            assert S.zone_of_label(label, S.POINT_GRID, zones) == dataset_module.point_zone(label, S.POINT_GRID, zones)


def test_a_worker_does_not_import_tensorflow():
    code = "import sys, touchwood.sweep; print(sorted(m for m in ('tensorflow', 'keras') if m in sys.modules))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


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
    raw = {"y": np.array([0, 1, 2, 1, 3, 0]), "audio_A": np.arange(6 * 4).reshape(6, 4), "fs": 16_000}
    out, kept = keep_tap_points(raw, labels)
    assert kept == ["p00_00", "p01_00"]
    assert out["y"].tolist() == [0, 1, 0]
    assert out["audio_A"][:, 0].tolist() == [0, 8, 20]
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
