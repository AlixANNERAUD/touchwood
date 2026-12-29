"""Helpers of the session-transfer experiment: calibration draws, per-domain transforms, layout."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sweep_data import make_dataset

from touchwood import sweep as S
from touchwood.features import audio_features, imu_features, normalise_per_tap

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "session_transfer.py"


@pytest.fixture(scope="module")
def transfer():
    specification = importlib.util.spec_from_file_location("session_transfer", SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def grid_taps(taps_per_point: int, columns: int = 16, rows: int = 8):
    """Zone and point of each tap of a full 16 x 8 point grid, with 4 x 2 zones."""
    labels = [f"p{c:02d}_{r:02d}" for r in range(rows) for c in range(columns)]
    point = np.repeat(np.arange(len(labels)), taps_per_point)
    zone = np.array([S.zone_of_label(label, (columns, rows), (4, 2)) for label in labels])
    return zone[point], point


@pytest.mark.parametrize("shots", [1, 2, 4, 8, 20])
@pytest.mark.parametrize("seed", range(5))
def test_the_calibration_draw_never_puts_a_test_point_in_calibration(transfer, shots, seed):
    y, point = grid_taps(taps_per_point=3)
    target = np.flatnonzero(np.random.default_rng(seed).random(len(y)) < 0.8)
    calibration, test = transfer.draw_calibration(target, y, point, shots, np.random.default_rng(seed))
    assert np.isin(calibration, target).all() and np.isin(test, target).all()
    assert not np.isin(point[test], point[calibration]).any()
    # Every target tap of another point is a test tap.
    assert set(test) == {row for row in target if point[row] not in set(point[calibration])}
    for zone in np.unique(y[target]):
        in_zone = calibration[y[calibration] == zone]
        available = target[y[target] == zone]
        assert len(in_zone) == min(shots, len(available))
        # One tap per point while the zone has enough points.
        assert len(np.unique(point[in_zone])) == min(shots, len(np.unique(point[available])))


def test_the_calibration_draw_is_reproducible_and_changes_with_the_seed(transfer):
    y, point = grid_taps(taps_per_point=2)
    target = np.arange(len(y))
    first = transfer.draw_calibration(target, y, point, 2, transfer.calibration_generator("early_to_late", 0, 2))
    again = transfer.draw_calibration(target, y, point, 2, transfer.calibration_generator("early_to_late", 0, 2))
    other = transfer.draw_calibration(target, y, point, 2, transfer.calibration_generator("early_to_late", 1, 2))
    assert np.array_equal(first[0], again[0])
    assert not np.array_equal(first[0], other[0])


def test_standardisation_uses_only_the_statistics_of_its_own_domain(transfer):
    generator = np.random.default_rng(0)
    matrix = generator.normal(size=(12, 3)) * [1.0, 5.0, 0.1] + [0.0, 10.0, -3.0]
    matrix[:, 2][:6] = 4.0  # a constant column in the first domain
    first, second = np.arange(6), np.arange(6, 10)
    out = transfer.standardise_per_domain(matrix, [first, second])
    block = matrix[first]
    scale = block.std(axis=0)
    scale[2] = 1.0
    np.testing.assert_allclose(out[first], (block - block.mean(axis=0)) / scale)
    np.testing.assert_allclose(out[second].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(out[second].std(axis=0), 1.0)
    np.testing.assert_array_equal(out[10:], matrix[10:])  # rows outside both domains do not change
    # A change in the second domain does not change the first domain.
    changed = matrix.copy()
    changed[second] = changed[second] * 7.0 + 100.0
    np.testing.assert_allclose(transfer.standardise_per_domain(changed, [first, second])[first], out[first])
    np.testing.assert_allclose(transfer.standardise_per_domain(changed, [first, second])[second], out[second])


def test_the_time_offset_removal_subtracts_the_median_of_each_domain(transfer):
    layout = transfer.Layout(level=(0,), time=(1, 2), width=3)
    matrix = np.array(
        [
            [5.0, 1.0, 10.0],
            [6.0, 2.0, 11.0],
            [7.0, 9.0, np.nan],
            [8.0, -1.0, 0.0],
            [9.0, -3.0, 4.0],
        ]
    )
    out = transfer.transform_matrix(matrix, "time_offset", layout, [np.arange(3), np.arange(3, 5)])
    expected = matrix.copy()
    expected[:3, 1] -= 2.0
    expected[:3, 2] -= 10.5  # the median ignores NaN
    expected[3:, 1] -= -2.0
    expected[3:, 2] -= 2.0
    np.testing.assert_allclose(out, expected)
    np.testing.assert_array_equal(out[:, 0], matrix[:, 0])
    assert transfer.transform_matrix(matrix, "without_time", layout, []).shape == (5, 1)
    np.testing.assert_array_equal(matrix[2, 2], np.nan)  # the input does not change


def test_the_level_normalisation_centres_only_the_level_columns(transfer):
    layout = transfer.Layout(level=(0, 2), time=(3,), width=4)
    matrix = np.array(
        [
            [1.0, 7.0, 2.0, 0.5],
            [3.0, 8.0, 4.0, 0.7],
            [10.0, 9.0, 20.0, 0.9],
            [12.0, 1.0, 30.0, 1.1],
            [14.0, 2.0, 40.0, 1.3],
        ]
    )
    domains = [np.arange(2), np.arange(2, 5)]
    out = transfer.transform_matrix(matrix, "level", layout, domains)
    np.testing.assert_allclose(out[:, 0], [-1.0, 1.0, -2.0, 0.0, 2.0])
    np.testing.assert_allclose(out[:, 2], [-1.0, 1.0, -10.0, 0.0, 10.0])
    np.testing.assert_array_equal(out[:, [1, 3]], matrix[:, [1, 3]])
    both = transfer.transform_matrix(matrix, "time_offset_level", layout, domains)
    np.testing.assert_allclose(both[:, 3], [-0.1, 0.1, -0.2, 0.0, 0.2])
    np.testing.assert_allclose(both[:, [0, 2]], out[:, [0, 2]])


def test_the_layout_selects_the_level_and_time_columns_of_the_sweep_matrix(transfer):
    generator = np.random.default_rng(1)
    boards = ("A", "B", "C")
    audio = {b: audio_features(generator.normal(0, 100 * (i + 1), size=(4, 800))) for i, b in enumerate(boards)}
    windows = {b: generator.normal(0, 10 * (i + 1), size=(4, 100, 6)) for i, b in enumerate(boards)}
    imu = {b: imu_features(windows[b]) for b in boards}
    configuration = S.Configuration(boards, "both", True, (4, 2), "rf")
    matrix = np.hstack([*S.handcrafted_blocks(configuration, audio, imu), np.zeros((4, 2))])
    layout = transfer.feature_layout(boards)
    assert layout.width == matrix.shape[1]
    assert layout.time == (matrix.shape[1] - 2, matrix.shape[1] - 1)
    levels = matrix[:, list(layout.level)].reshape(4, 3, 8)
    for i, board in enumerate(boards):
        np.testing.assert_allclose(levels[:, i, :2], audio[board][:, 16:18])
        centred = windows[board] - windows[board].mean(axis=1, keepdims=True)
        rms = np.log10(np.sqrt((centred**2).mean(axis=1)) + 1e-9)[:, :3]
        peak = np.log10(np.abs(centred).max(axis=1) + 1e-9)[:, :3]
        np.testing.assert_allclose(levels[:, i, 2:], np.stack([rms, peak], axis=2).reshape(4, 6))


def test_the_guided_takes_join_the_late_passes_when_they_start_after_the_early_passes(transfer):
    sessions = np.array(["s2"] * 7 + ["s1"])
    labels = np.array(
        [
            "sequence_pass1_2taps_rowmajor",
            "sequence_pass3_2taps_rowmajor",
            "p00_00",
            "p02_02",
            "sequence_pass4_2taps_rowmajor",
            "sequence_pass7_2taps_rowmajor",
            "p04_04",
            "sequence_pass5_2taps_rowmajor",
        ]
    )
    stamps = np.array(["165039", "170520", "172416", "172432", "175022", "180315", "160000", "175410"])
    early, late, note = transfer.pass_groups(sessions, labels, stamps, "s2")
    assert early.tolist() == [True, True, False, False, False, False, False, False]
    assert late.tolist() == [False, False, True, True, True, True, False, False]
    assert "2 guided taps join" in note and "1 guided taps left out" in note
    early, late, note = transfer.pass_groups(sessions, labels, stamps, "s2", include_guided=False)
    assert late.tolist() == [False, False, False, False, True, True, False, False]
    assert "3 guided taps left out" in note


def test_the_double_tap_accuracy_uses_the_pairs_inside_the_scored_rows(transfer):
    y = np.array([0, 0, 1, 1, 2, 2])
    pairs = np.array([[0, 1], [2, 3], [4, 5]])
    classes = np.array([0, 1, 2])
    scores = np.array(
        [
            [0.9, 0.1, 0.0],  # right
            [0.4, 0.6, 0.0],  # wrong, but the pair is right
            [0.6, 0.4, 0.0],  # wrong
            [0.7, 0.3, 0.0],  # wrong
            [0.0, 0.0, 1.0],
        ]
    )
    rows = np.array([0, 1, 2, 3, 4])
    result = transfer.scores_accuracy(scores, classes, rows, y, pairs)
    assert result == {"single": 0.4, "double": 0.5, "n_test": 5, "n_pairs": 2}
    subset = transfer.scores_accuracy(scores, classes, rows, y, pairs, subset=np.array([0, 1, 4]))
    assert subset == {"single": pytest.approx(2 / 3), "double": 1.0, "n_test": 3, "n_pairs": 1}


def test_the_layout_width_follows_the_normalisation_of_the_time_differences(transfer):
    for boards in (("A", "B"), ("A", "B", "C"), ("A", "B", "C", "D")):
        counts = {"none": len(boards) - 1, "per-tap": len(boards), "both": 2 * len(boards) - 1}
        blocks = len(boards) * (transfer.AUDIO_FEATURES + transfer.IMU_FEATURES)
        base = transfer.feature_layout(boards)
        assert base == transfer.feature_layout(boards, "none")
        for normalisation, count in counts.items():
            layout = transfer.feature_layout(boards, normalisation)
            assert layout.width == blocks + count and len(layout.time) == count
            assert layout.time == tuple(range(blocks, blocks + count))
            assert layout.level == base.level
        assert transfer.feature_layout(boards, "per-tap").raw_time == ()
        assert transfer.feature_layout(boards, "both").raw_time == tuple(range(blocks, blocks + len(boards) - 1))
    with pytest.raises(ValueError, match="unknown time-difference normalisation"):
        transfer.feature_layout(("A", "B"), "median")


@pytest.mark.parametrize("normalisation", ["none", "per-tap", "both"])
def test_the_experiment_has_the_layout_width_for_each_normalisation(transfer, normalisation):
    experiment = transfer.build_experiment(cnn_dataset(transfer, missing_time=0.1), normalisation=normalisation)
    counts = {"none": 2, "per-tap": 3, "both": 5}
    assert experiment.matrix.shape[1] == experiment.layout.width
    assert experiment.time.shape[1] == counts[normalisation] == len(experiment.layout.time)
    np.testing.assert_array_equal(experiment.matrix[:, list(experiment.layout.time)], experiment.time)


def test_the_normalisation_none_gives_the_inputs_of_the_code_without_the_option(transfer):
    dataset = cnn_dataset(transfer, missing_time=0.1)
    boards = ("A", "B", "C")
    data = dataset.for_configuration(S.Configuration(boards, "both", True, (4, 2), "rf"))
    for experiment in (
        transfer.build_experiment(dataset, with_windows=True),
        transfer.build_experiment(dataset, with_windows=True, normalisation="none"),
    ):
        assert experiment.matrix.tobytes() == data.matrix[data.rows].tobytes()
        assert experiment.time.tobytes() == data.time[data.rows].tobytes()
        assert experiment.layout == transfer.feature_layout(boards)
        assert experiment.layout.width == data.matrix.shape[1]


def test_the_per_tap_columns_are_the_normalisation_of_the_raw_differences(transfer):
    dataset = cnn_dataset(transfer, missing_time=0.1)
    raw = transfer.build_experiment(dataset)
    per_tap = transfer.build_experiment(dataset, normalisation="per-tap")
    both = transfer.build_experiment(dataset, normalisation="both")
    expected = normalise_per_tap(raw.time)
    assert np.isnan(raw.time).any()
    np.testing.assert_array_equal(per_tap.time, expected)
    np.testing.assert_array_equal(both.time[:, :2], raw.time)
    np.testing.assert_array_equal(both.time[:, 2:], expected)
    # The columns before the time columns do not depend on the normalisation.
    np.testing.assert_array_equal(per_tap.matrix[:, : raw.layout.time[0]], raw.matrix[:, : raw.layout.time[0]])


def test_the_standardisation_covers_the_per_tap_columns_of_the_rf_matrix(transfer):
    dataset = cnn_dataset(transfer, missing_time=0.1)
    experiment = transfer.build_experiment(dataset, normalisation="per-tap")
    source, target = experiment.domains["session1"], experiment.domains["session2"]
    shifted = experiment.matrix.copy()
    columns = list(experiment.layout.time)
    shifted[np.ix_(target, columns)] = shifted[np.ix_(target, columns)] * 5.0 + 3.0
    out = transfer.transform_matrix(shifted, "standardise", experiment.layout, [source, target])
    assert out.shape == experiment.matrix.shape
    for rows in (source, target):
        np.testing.assert_allclose(np.nanmean(out[np.ix_(rows, columns)], axis=0), 0.0, atol=1e-9)
        np.testing.assert_allclose(np.nanstd(out[np.ix_(rows, columns)], axis=0), 1.0, rtol=1e-9)
    # `without_time` removes all per-tap columns.
    removed = transfer.transform_matrix(experiment.matrix, "without_time", experiment.layout, [])
    assert removed.shape[1] == experiment.layout.width - 3
    # The causal statistics also take the per-tap columns.
    ordered = experiment.ordered(source), experiment.ordered(target)
    causal = transfer.causal_matrix(experiment.matrix, *ordered, 16)
    assert causal.shape == experiment.matrix.shape
    # A tap without a time keeps NaN in all its per-tap columns, as in the raw columns.
    np.testing.assert_array_equal(np.isnan(causal[:, columns]), np.isnan(experiment.matrix[:, columns]))


def test_the_time_offset_transforms_need_raw_time_differences(transfer):
    dataset = cnn_dataset(transfer, missing_time=0.1)
    domains = [np.arange(0, 100), np.arange(100, 200)]
    raw = transfer.build_experiment(dataset)
    per_tap = transfer.build_experiment(dataset, normalisation="per-tap")
    both = transfer.build_experiment(dataset, normalisation="both")
    for transform in ("time_offset", "time_offset_level"):
        with pytest.raises(ValueError, match="needs raw time differences"):
            transfer.transform_matrix(per_tap.matrix, transform, per_tap.layout, domains)
    # With both, the offset changes the raw columns only. The per-tap columns keep their values.
    out = transfer.transform_matrix(both.matrix, "time_offset", both.layout, domains)
    raw_columns, per_tap_columns = list(both.layout.raw_time), list(both.layout.time[2:])
    np.testing.assert_allclose(
        out[:, raw_columns], transfer.centre_per_domain(raw.matrix, raw.layout.time, domains)[:, raw_columns]
    )
    np.testing.assert_array_equal(out[:, per_tap_columns], both.matrix[:, per_tap_columns])
    # Without a normalisation, the transform is as before.
    np.testing.assert_array_equal(
        transfer.transform_matrix(raw.matrix, "time_offset", raw.layout, domains),
        transfer.centre_per_domain(raw.matrix, raw.layout.time, domains),
    )


def test_the_command_line_leaves_the_time_offset_out_of_the_per_tap_run(transfer):
    arguments = transfer.parse_arguments(["--output", "x"])
    assert arguments.time_difference_normalisation == "none" and arguments.transforms == transfer.TRANSFORMS
    arguments = transfer.parse_arguments(["--output", "x", "--time-difference-normalisation", "both"])
    assert arguments.transforms == transfer.TRANSFORMS
    arguments = transfer.parse_arguments(["--output", "x", "--time-difference-normalisation", "per-tap"])
    assert "time_offset" not in arguments.transforms and "time_offset_level" not in arguments.transforms
    assert "standardise" in arguments.transforms and "without_time" in arguments.transforms
    with pytest.raises(SystemExit):
        transfer.parse_arguments(
            ["--output", "x", "--time-difference-normalisation", "per-tap", "--transforms", "none,time_offset"]
        )
    with pytest.raises(SystemExit):
        transfer.parse_arguments(["--output", "x", "--time-difference-normalisation", "median"])


def test_check_setup_stops_on_another_time_difference_normalisation(transfer, tmp_path):
    setup = small_setup(time_difference_normalisation="per-tap")
    transfer.check_setup(tmp_path, setup)
    transfer.check_setup(tmp_path, dict(setup))
    with pytest.raises(ValueError, match="time_difference_normalisation"):
        transfer.check_setup(tmp_path, {**setup, "time_difference_normalisation": "both"})
    # A folder of an older run has no value: it used `none`.
    older = tmp_path / "older"
    transfer.check_setup(older, small_setup())
    transfer.check_setup(older, small_setup(time_difference_normalisation="none"))
    with pytest.raises(ValueError, match="time_difference_normalisation"):
        transfer.check_setup(older, setup)


def small_experiment(transfer) -> object:
    """Two sessions of taps whose level features follow the zone, with a level shift between the sessions."""
    generator = np.random.default_rng(2)
    y, point = grid_taps(taps_per_point=2)
    y, point = np.concatenate([y, y]), np.concatenate([point, point])
    session = np.repeat([0, 1], len(y) // 2)
    layout = transfer.Layout(level=(0, 1, 2), time=(3,), width=4)
    levels = [y + generator.normal(0, 0.3, len(y)) + 4.0 * session for _ in range(3)]
    matrix = np.column_stack([*levels, generator.normal(0, 1.0, len(y))])
    pairs = np.arange(len(y)).reshape(-1, 2)
    domains = {
        "session1": np.flatnonzero(session == 0),
        "session2": np.flatnonzero(session == 1),
        "session2_early": np.flatnonzero(session == 1)[::2],
        "session2_late": np.flatnonzero(session == 1)[1::2],
    }
    return transfer.Experiment(
        matrix, y, point, pairs, domains, layout, np.arange(len(y)), np.arange(len(y)) % 4 < 2, ["a note"]
    )


def small_setup(**values) -> dict:
    return {
        "data": "small",
        "quick": True,
        "boards": ["ABC"],
        "draws": 2,
        "shots": [1, 2],
        "weights": [1.0, 5.0],
        "reference_seeds": 1,
        "causal_taps": [8, "all"],
        "cnn_width": 1.0,
        "cnn_learning_rate": 0.01,
        "cnn_epochs": 2,
        "domain_taps": {"ABC": {}},
        "notes": {"ABC": []},
        **values,
    }


def test_a_small_run_writes_every_unit_and_the_report(transfer, tmp_path):
    experiments = {"ABC": small_experiment(transfer)}
    settings = transfer.Settings(S.Plan.quick_plan(), (1, 2), (1.0, 5.0), (8, "all"))
    tasks = transfer.build_tasks(
        experiments,
        settings.plan,
        directions=("session1_to_session2",),
        transforms=("none", "level", "standardise"),
        models=("logreg",),
        draws=2,
        reference_seeds=1,
    )
    assert sum(t["kind"] == "reference" for t in tasks) == 3
    failed = transfer.run_tasks(tasks, 1, (experiments, settings, tmp_path), log=lambda _: None)
    assert failed == []
    units = transfer.read_units(tmp_path)
    assert len(units) == len(tasks)
    assert all("scores" not in u for u in units)
    stored = json.loads(transfer.unit_path(tmp_path, tasks[0]).read_text())
    assert len(stored["rows"]) == len(stored["scores"]) == 256 and len(stored["scores"][0]) == 8
    first = next(u for u in units if u["kind"] == "transfer")
    assert [(f["shots"], f["calibration"]) for f in first["few_shot"]] == [
        (1, "weight 1"),
        (1, "weight 5"),
        (2, "weight 1"),
        (2, "weight 5"),
    ]
    assert all(f["n_calibration"] == 8 * f["shots"] for f in first["few_shot"])
    assert all(f["n_test"] == 256 - 2 * 8 * f["shots"] for f in first["few_shot"])
    assert 0 < first["band_n_test"] < first["n_test"]
    # Only the standardisation has causal results. Both N score the taps after the first 8 of each order.
    keys = [("recording", "8"), ("recording", "all"), ("random", "8"), ("random", "all")]
    for unit in (u for u in units if u["kind"] == "transfer"):
        assert [(e["order"], e["taps"]) for e in unit["later"]] == keys
        assert [(e["order"], e["taps"]) for e in unit["causal"]] == (keys if unit["transform"] == "standardise" else [])
        assert all(e["n_test"] == 248 for e in [*unit["later"], *unit["causal"]])
    # The level normalisation removes the shift between the sessions.
    level = [u["single"] for u in units if u["kind"] == "transfer" and u["transform"] == "level"]
    none = [u["single"] for u in units if u["kind"] == "transfer" and u["transform"] == "none"]
    assert min(level) > max(none)
    (tmp_path / "setup.json").write_text(json.dumps(small_setup()))
    report = transfer.write_report(tmp_path).read_text()
    assert "laptop check" in report and "level normalisation per board" in report
    assert "Causal standardisation" in report and "double tap outside the band" in report
    assert (tmp_path / "few_shot_ABC.png").exists() and (tmp_path / "causal.csv").exists()
    # A second run finds every unit done.
    messages = []
    transfer.run_tasks(tasks, 1, (experiments, settings, tmp_path), log=messages.append)
    assert f"{len(tasks)} already done, 0 to run" in messages[0]


def test_check_setup_stops_on_other_draws_or_seeds(transfer, tmp_path):
    setup = small_setup()
    transfer.check_setup(tmp_path, setup)
    transfer.check_setup(tmp_path, dict(setup))
    for name, value in (("draws", 3), ("reference_seeds", 3), ("cnn_width", 2.0), ("boards", ["ABCD"])):
        with pytest.raises(ValueError, match=name):
            transfer.check_setup(tmp_path, {**setup, name: value})


def test_the_band_holds_the_points_next_to_an_internal_border(transfer):
    # Columns 3 and 4 are at 35 and 45 cm, 5 cm from the border at 40 cm. Columns 2 and 5 are 15 cm from it.
    labels = ["p02_01", "p03_01", "p04_01", "p05_01", "p00_03", "p00_04", "p00_00", "p15_07"]
    assert transfer.outside_band(labels).tolist() == [True, False, False, True, False, False, True, True]
    # 10 cm columns of 16 and 8 rows: 3 border columns of 2 points and one border row of 2 points.
    grid = transfer.outside_band([f"p{c:02d}_{r:02d}" for r in range(8) for c in range(16)])
    assert grid.sum() == (16 - 6) * (8 - 2)


def test_the_band_metrics_use_only_the_taps_outside_the_band(transfer):
    y = np.array([0, 0, 1, 1])
    pairs = np.array([[0, 1], [2, 3]])
    scores = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.9, 0.1]])
    outside = np.array([True, True, False, False])
    result = transfer.scores_accuracy(scores, np.array([0, 1]), np.arange(4), y, pairs, outside=outside)
    assert (result["single"], result["double"], result["n_test"], result["n_pairs"]) == (0.5, 0.5, 4, 2)
    assert (result["band_single"], result["band_double"]) == (1.0, 1.0)
    assert (result["band_n_test"], result["band_n_pairs"]) == (2, 1)


def test_the_recording_order_follows_the_take_stamp_then_the_row(transfer):
    sessions = np.array(["s2", "s2", "s2", "s1", "s2"])
    stamps = np.array(["180000", "170000", "180000", "190000", "170000"])
    assert transfer.recording_ranks(sessions, stamps).tolist() == [3, 1, 4, 0, 2]


def test_the_causal_statistics_of_all_taps_equal_the_standardisation_per_domain(transfer):
    generator = np.random.default_rng(3)
    matrix = generator.normal(size=(30, 4)) * [1.0, 50.0, 0.01, 0.0] + [0.0, 4000.0, -3.0, 4.1]
    matrix[[2, 17], 0] = np.nan
    source, target = np.arange(10), np.arange(10, 30)
    expected = transfer.standardise_per_domain(matrix, [source, target])
    # The fourth column is constant: both give 0.
    np.testing.assert_allclose(transfer.causal_matrix(matrix, source, target, 1000), expected, atol=1e-8)


@pytest.mark.parametrize("causal", [1, 8, "all"])
def test_the_causal_statistics_use_no_later_tap(transfer, causal):
    generator = np.random.default_rng(4)
    matrix = generator.normal(size=(40, 3))
    source, target = np.arange(10), generator.permutation(np.arange(10, 40))  # recording order
    out = transfer.causal_matrix(matrix, source, target, causal)
    first = 20 if causal == "all" else causal
    changed = matrix.copy()
    changed[target[first:]] = generator.normal(5.0, 3.0, size=(len(target) - first, 3))
    after = transfer.causal_matrix(changed, source, target, causal)
    np.testing.assert_array_equal(after[source], out[source])
    np.testing.assert_array_equal(after[target[:first]], out[target[:first]])
    # A later tap keeps its statistics: only its own change shows (fixed N), or none before the change (all).
    mean, scale = transfer.history_statistics(matrix[target, None, :], transfer.history_counts(30, causal))
    changed_mean, changed_scale = transfer.history_statistics(
        changed[target, None, :], transfer.history_counts(30, causal)
    )
    stop = first + 1 if causal == "all" else len(target)
    np.testing.assert_array_equal(changed_mean[:stop], mean[:stop])
    np.testing.assert_array_equal(changed_scale[:stop], scale[:stop])


def test_the_random_order_holds_the_target_taps_and_is_the_same_for_every_model(transfer):
    experiment = small_experiment(transfer)
    task = {"direction": "session1_to_session2", "draw": 1, "model": "rf"}
    orders = transfer.target_orders(experiment, task)
    target = experiment.domains["session2"]
    np.testing.assert_array_equal(orders["recording"], target)
    assert not np.array_equal(orders["random"], target)
    np.testing.assert_array_equal(np.sort(orders["random"]), target)
    other = transfer.target_orders(experiment, {**task, "model": "cnn"})
    np.testing.assert_array_equal(other["random"], orders["random"])
    np.testing.assert_array_equal(transfer.later_rows(orders["random"], 16), np.sort(orders["random"][16:]))
    np.testing.assert_array_equal(transfer.later_rows(orders["random"], "all"), np.sort(orders["random"][8:]))


def cnn_dataset(transfer, **options):
    """Boards A, B and C, two sessions. Session 2 has two takes: an early pass and a late pass."""
    dataset = make_dataset(boards=("A", "B", "C"), sessions=(transfer.SESSION_ONE, transfer.SESSION_TWO), **options)
    per_session = dataset.taps // 2
    early = np.arange(dataset.taps) % 4 < 2
    session_two = np.arange(dataset.taps) >= per_session
    dataset.raw["take_label"] = np.where(
        session_two & ~early, "sequence_pass4_2taps_rowmajor", "sequence_pass1_2taps_rowmajor"
    )
    dataset.raw["take_stamp"] = np.where(session_two & ~early, "180000", "170000")
    dataset.raw["tap_pair"] = np.arange(dataset.taps) // 2 * 2
    dataset.pairs = dataset._find_pairs()
    return dataset


def test_the_cnn_inputs_and_scores_without_adaptation_are_those_of_the_sweep(transfer):
    pytest.importorskip("torch")
    dataset = cnn_dataset(transfer)
    experiment = transfer.build_experiment(dataset, with_windows=True)
    data = dataset.for_configuration(S.Configuration(("A", "B", "C"), "both", True, (4, 2), "cnn"))
    source, target = experiment.domains["session1"], experiment.domains["session2"]
    inputs = transfer.model_inputs(experiment, "cnn", "none", source, target)
    expected = S.cnn_inputs(data, source)
    assert inputs.keys() == expected.keys()
    for name, values in expected.items():
        np.testing.assert_array_equal(inputs[name], values)
    plan = S.Plan(cnn_epochs=1)
    settings = transfer.Settings(plan, (), (), (), cnn_width=1.0, cnn_learning_rate=0.01)
    fitted = transfer.fit_cnn(experiment, settings, inputs, source, seed=1)
    sweep = S.cnn_fit_predict(data, {"width": 1.0, "learning_rate": 0.01}, source, target, 1, plan, return_scores=True)
    np.testing.assert_allclose(transfer.predict(fitted, inputs, target)[0], sweep.scores, atol=1e-6)


def test_the_cnn_standardisation_uses_the_statistics_of_each_domain_and_no_later_tap(transfer):
    dataset = cnn_dataset(transfer)
    experiment = transfer.build_experiment(dataset, with_windows=True)
    source, target = experiment.domains["session1"], experiment.domains["session2"]
    inputs = transfer.model_inputs(experiment, "cnn", "standardise", source, target)
    for rows in (source, target):
        for board in experiment.boards:
            np.testing.assert_allclose(inputs[f"imu_{board}"][rows].mean(axis=(0, 1, 2)), 0.0, atol=1e-5)
            np.testing.assert_allclose(inputs[f"imu_{board}"][rows].std(axis=(0, 1, 2)), 1.0, rtol=1e-4)
            np.testing.assert_allclose(inputs[f"loge_{board}"][rows].mean(), 0.0, atol=1e-5)
        np.testing.assert_allclose(inputs["time"][rows].std(axis=0), 1.0, rtol=1e-4)
    raw = transfer.model_inputs(experiment, "cnn", "none", source, target)
    np.testing.assert_array_equal(inputs["audio_A"], raw["audio_A"])

    # The taps after the first 16 of the target domain change. No other tap changes.
    ordered = experiment.ordered(target)
    assert ordered.tolist() != target.tolist()  # the early take comes first
    causal = transfer.model_inputs(experiment, "cnn", "standardise", source, target, 16)
    later = ordered[16:]
    for board in experiment.boards:
        experiment.windows[f"imu_{board}"][later] *= 3.0
        experiment.windows[f"audio_{board}"][later] *= 5.0
    experiment.time[later] += 7.0
    changed = transfer.model_inputs(experiment, "cnn", "standardise", source, target, 16)
    kept = np.setdiff1d(np.arange(len(experiment.y)), later)
    for name in causal:
        np.testing.assert_array_equal(changed[name][kept], causal[name][kept])
    assert not np.array_equal(changed["time"][later], causal["time"][later])
    # A later tap uses the statistics of the first 16 taps only.
    first = experiment.time[ordered[:16]]
    expected = (experiment.time[later[0]] - np.nanmean(first, axis=0)) / np.nanstd(first, axis=0)
    np.testing.assert_allclose(changed["time"][later[0]], expected, rtol=1e-6)


def test_a_small_cnn_run_calibrates_with_weights_and_the_head(transfer, tmp_path):
    pytest.importorskip("torch")
    experiments = {"ABC": transfer.build_experiment(cnn_dataset(transfer), with_windows=True)}
    settings = transfer.Settings(S.Plan(cnn_epochs=2), (1,), (3.0,), (8,))
    tasks = transfer.build_tasks(
        experiments,
        settings.plan,
        directions=("session2_to_session1",),
        transforms=transfer.TRANSFORMS,
        models=("cnn",),
        draws=1,
        reference_seeds=0,
    )
    assert [t["transform"] for t in tasks] == ["none", "standardise"]
    assert transfer.run_tasks(tasks, 1, (experiments, settings, tmp_path), log=lambda _: None) == []
    units = transfer.read_units(tmp_path)
    assert all([f["calibration"] for f in u["few_shot"]] == ["weight 3", "head"] for u in units)
    assert [len(u["causal"]) for u in sorted(units, key=lambda u: u["transform"])] == [0, 2]


def test_the_second_training_starts_from_the_first_fit_and_keeps_its_taps(transfer, monkeypatch):
    torch_cnn = pytest.importorskip("touchwood.torch_cnn", exc_type=ImportError)
    experiment = transfer.build_experiment(cnn_dataset(transfer), with_windows=True)
    source, target = experiment.domains["session1"], experiment.domains["session2"]
    inputs = transfer.model_inputs(experiment, "cnn", "none", source, target)
    calls, original = [], torch_cnn.fit_cnn

    def recorded(*positional, **options):
        result = original(*positional, **options)
        calls.append((positional, options, result))
        return result

    monkeypatch.setattr(torch_cnn, "fit_cnn", recorded)
    once = transfer.Settings(S.Plan(cnn_epochs=2), (), ())
    transfer.fit_cnn(experiment, once, inputs, source, 0)
    assert len(calls) == 1
    calls.clear()

    twice = transfer.Settings(S.Plan(cnn_epochs=2), (), (), cnn_second_training=True)
    calibration = target[:3]
    result = transfer.fit_cnn(experiment, twice, inputs, source, 0, calibration, 2.0)
    (first_rows, first, first_result), (second_rows, second, second_result) = calls
    assert result is second_result
    assert first["initial"] is None and second["initial"] is first_result.model
    assert (first["learning_rate"], second["learning_rate"]) == (0.01, S.CNN_FINE_TUNING_LEARNING_RATE)
    assert first["epochs"] == second["epochs"] == 2
    # The fit rows (with the calibration taps) and the validation rows are the same, and hold no other target tap.
    np.testing.assert_array_equal(first_rows[1], second_rows[1])
    np.testing.assert_array_equal(first_rows[2], second_rows[2])
    used = np.union1d(second_rows[1], second_rows[2])
    np.testing.assert_array_equal(np.intersect1d(used, target), np.sort(calibration))


def test_check_setup_stops_on_the_second_training_of_an_older_run(transfer, tmp_path):
    transfer.check_setup(tmp_path, small_setup())
    transfer.check_setup(tmp_path, small_setup(cnn_second_training=False))
    with pytest.raises(ValueError, match="cnn_second_training"):
        transfer.check_setup(tmp_path, small_setup(cnn_second_training=True))


def test_report_only_without_setup_returns_error(transfer, tmp_path, capsys):
    assert transfer.main(["--report-only", "--output", str(tmp_path / "missing")]) == 2
    assert "cannot write the report" in capsys.readouterr().err


# --------------------------------------------------------------------------- online adaptation


def test_the_running_statistics_equal_the_history_statistics(transfer):
    generator = np.random.default_rng(5)
    values = generator.normal(size=(25, 7, 3)) * [1.0, 300.0, 0.0] + [0.0, 4000.0, 4.1]
    values[3, :, 0] = np.nan
    expected_mean, expected_scale = transfer.history_statistics(values, np.arange(25))
    count, mean, m2 = transfer.tap_statistics(values)
    statistics = transfer.RunningStatistics.empty(1, 3)
    for tap in range(25):
        running_mean, running_scale = statistics.mean_scale()
        np.testing.assert_allclose(running_mean[0], expected_mean[tap], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(running_scale[0], expected_scale[tap], rtol=1e-9)
        statistics.update(count[[tap]], mean[[tap]], m2[[tap]], np.ones(1))
    # The weight 0 does not change the state.
    state = [part.copy() for part in (statistics.count, statistics.mean, statistics.m2)]
    statistics.update(count[[0]] + 5.0, mean[[0]] + 100.0, m2[[0]] + 100.0, np.zeros(1))
    for before, after in zip(state, (statistics.count, statistics.mean, statistics.m2)):
        np.testing.assert_array_equal(after, before)


class RecordingModel:
    """Two classes. The confidence is 0.9 if the first input is positive, else 0.6. It records its inputs."""

    classes_ = np.array([0, 1])

    def __init__(self):
        self.inputs = []

    def predict_proba(self, inputs):
        self.inputs.append(inputs.copy())
        confidence = np.where(inputs[:, 0] > 0, 0.9, 0.6)
        return np.column_stack([confidence, 1 - confidence])


def run_online(transfer, matrix, threshold, initial=4, weighted=False):
    """One state on the rows of `matrix` in order: the model inputs of the later taps, and the weights."""
    model = RecordingModel()
    _, weights, _ = transfer.online_adaptation(
        model,
        transfer.feature_taps(matrix),
        np.arange(len(matrix))[None],
        np.array([initial]),
        np.array([threshold]),
        np.array([weighted]),
    )
    return np.concatenate(model.inputs), weights[0]


def test_a_rejected_tap_does_not_change_the_online_statistics(transfer):
    matrix = np.random.default_rng(6).normal(size=(30, 2))
    inputs, weights = run_online(transfer, matrix, 0.7)
    rejected = np.flatnonzero(weights == 0)
    accepted = np.flatnonzero(weights[4:] > 0) + 4
    assert len(rejected) and len(accepted)
    assert (weights[:4] == 1).all() and rejected.min() >= 4
    # The second column does not change the confidence. It changes the statistics only through an accepted tap.
    for tap, kept in ((rejected[0], True), (accepted[0], False)):
        changed = matrix.copy()
        changed[tap, 1] += 50.0
        changed_inputs, changed_weights = run_online(transfer, changed, 0.7)
        np.testing.assert_array_equal(changed_weights, weights)
        # Inputs row i is the tap i + 4.
        later = np.arange(tap - 3, len(inputs))
        assert np.array_equal(changed_inputs[later], inputs[later]) == kept
    # A weighted update counts with the confidence.
    _, weighted = run_online(transfer, matrix, 0.7, weighted=True)
    assert set(np.round(weighted, 3)) == {0.0, 0.9, 1.0}
    # No confidence passes a high threshold: the statistics stay those of the initial taps.
    inputs, weights = run_online(transfer, matrix, 0.95)
    assert (weights[4:] == 0).all()
    mean, scale = transfer.history_statistics(matrix[:, None, :], transfer.history_counts(len(matrix), 4))
    np.testing.assert_allclose(inputs, ((matrix - mean) / scale)[4:])


def fitted_logreg(transfer, experiment):
    source = experiment.domains["session1"]
    matrix = transfer.standardise_per_domain(experiment.matrix, [source])
    return transfer.fit_sklearn(matrix, experiment.y, "logreg", {"C": 1.0}, source, 0)


def test_the_online_adaptation_with_threshold_0_equals_the_running_statistics(transfer):
    experiment = small_experiment(transfer)
    source, target = experiment.domains["session1"], experiment.domains["session2"]
    fitted = fitted_logreg(transfer, experiment)
    order = np.random.default_rng(7).permutation(len(target))
    scores, weights, _ = transfer.online_adaptation(
        fitted,
        transfer.feature_taps(experiment.matrix[target]),
        order[None],
        np.array([8]),
        np.array([0.0]),
        np.array([False]),
    )
    assert (weights == 1).all() and np.isnan(scores[0, :8]).all()
    running = transfer.causal_matrix(experiment.matrix, source, target[order], "all")
    np.testing.assert_allclose(scores[0, 8:], fitted.predict_proba(running[target[order[8:]]]), atol=1e-9)


def test_no_later_tap_changes_an_online_prediction(transfer):
    experiment = small_experiment(transfer)
    target = experiment.domains["session2"]
    fitted = fitted_logreg(transfer, experiment)
    # Two states in different orders, with and without weights.
    sequences = np.stack([np.arange(len(target)), np.arange(len(target))[::-1]])

    def run(matrix):
        return transfer.online_adaptation(
            fitted,
            transfer.feature_taps(matrix),
            sequences,
            np.array([8, 16]),
            np.array([0.5, 0.3]),
            np.array([False, True]),
        )[:2]

    matrix = experiment.matrix[target]
    scores, weights = run(matrix)
    assert 0 < (weights[0, 8:] > 0).mean() < 1
    for state in range(2):
        changed = matrix.copy()
        changed[sequences[state, 100:]] += np.random.default_rng(8).normal(20.0, 5.0, size=changed[100:].shape)
        changed_scores, changed_weights = run(changed)
        np.testing.assert_array_equal(changed_scores[state, :100], scores[state, :100])
        np.testing.assert_array_equal(changed_weights[state, :100], weights[state, :100])
        assert not np.array_equal(changed_scores[state, 100:], scores[state, 100:])


def test_the_online_results_use_no_label_of_the_target(transfer):
    experiment = small_experiment(transfer)
    task = {"kind": "transfer", "boards": "ABC", "direction": "session1_to_session2"}
    task.update(transform="standardise", model="logreg", draw=0)
    settings = transfer.Settings(S.Plan.quick_plan(), (), (), (), online_taps=(8,), online_thresholds=(0.5,))
    entries = transfer.transfer_task(experiment, task, settings)["online"]
    target = experiment.domains["session2"]
    experiment.y[target] = np.random.default_rng(9).permutation(experiment.y[target])
    other = transfer.transfer_task(experiment, task, settings)["online"]
    keys = ("order", "taps", "method", "threshold", "update_fraction", "update_weight", "rows", "scores")
    assert [{k: e[k] for k in keys} for e in other] == [{k: e[k] for k in keys} for e in entries]
    assert [e["single"] for e in other] != [e["single"] for e in entries]


def test_the_cnn_online_inputs_are_those_of_the_running_statistics(transfer):
    dataset = cnn_dataset(transfer)
    experiment = transfer.build_experiment(dataset, with_windows=True)
    source, target = experiment.domains["session1"], experiment.domains["session2"]
    # Two states in one batch, each with its own order, as in the online run.
    orders = [np.random.default_rng(seed).permutation(len(target)) for seed in (10, 11)]
    expected = [
        transfer.cnn_inputs(experiment, "standardise", experiment.ordered(source), target[order], "all")
        for order in orders
    ]
    taps = transfer.cnn_taps(experiment, target)
    statistics = transfer.RunningStatistics.empty(len(orders), taps.count.shape[1])
    for position in range(len(target)):
        batch_taps = np.array([order[position] for order in orders])
        batch = taps.inputs(batch_taps, *statistics.mean_scale())
        assert batch.keys() == expected[0].keys()
        if position:
            for state, tap in enumerate(batch_taps):
                for name, values in expected[state].items():
                    np.testing.assert_allclose(batch[name][state], values[target[tap]], rtol=1e-5, atol=1e-5)
        statistics.update(taps.count[batch_taps], taps.mean[batch_taps], taps.m2[batch_taps], np.ones(len(orders)))


def test_the_weighted_running_statistics_are_the_weighted_mean_and_variance(transfer):
    generator = np.random.default_rng(3)
    values = generator.normal(2.0, 3.0, size=(20, 4))
    weights = generator.uniform(0.0, 1.0, size=20)
    weights[[0, 5]] = 0.0
    count, mean, m2 = transfer.tap_statistics(values[:, None, :])
    statistics = transfer.RunningStatistics.empty(1, 4)
    for tap, weight in enumerate(weights):
        statistics.update(count[[tap]], mean[[tap]], m2[[tap]], np.array([weight]))
    expected_mean = np.average(values, axis=0, weights=weights)
    expected_variance = np.average((values - expected_mean) ** 2, axis=0, weights=weights)
    np.testing.assert_allclose(statistics.count[0], weights.sum())
    np.testing.assert_allclose(statistics.mean[0], expected_mean)
    np.testing.assert_allclose(statistics.m2[0] / statistics.count[0], expected_variance)


def test_a_small_online_run_writes_the_report(transfer, tmp_path):
    experiments = {"ABC": small_experiment(transfer)}
    settings = transfer.Settings(S.Plan.quick_plan(), (1,), (1.0,), (8,), online_taps=(8, 16), online_thresholds=(0.5,))
    tasks = transfer.build_tasks(
        experiments,
        settings.plan,
        directions=("session1_to_session2",),
        transforms=("standardise",),
        models=("logreg",),
        draws=1,
        reference_seeds=0,
    )
    assert transfer.run_tasks(tasks, 1, (experiments, settings, tmp_path), log=lambda _: None) == []
    (tmp_path / "setup.json").write_text(
        json.dumps(small_setup(online_taps=[8, 16], online_thresholds=[0.5], draws=1, shots=[1], weights=[1.0]))
    )
    report = transfer.write_report(tmp_path).read_text()
    assert "### Online adaptation" in report and "confident, weighted" in report
    lines = (tmp_path / "online.csv").read_text().splitlines()
    # 2 orders x 2 N x (transductive, initial, running, confident 0.5, weighted 0 and 0.5).
    assert len(lines) == 1 + 2 * 2 * 6
    # Every method of one order and N has the same test taps.
    online = pd.read_csv(tmp_path / "online.csv")
    assert (online.groupby(["order", "taps"]).n_test.nunique() == 1).all()
    assert "| Weight |" in report


def test_the_online_options_are_off_by_default(transfer):
    arguments = transfer.parse_arguments(["--output", "x"])
    assert not arguments.online and arguments.online_taps == (8, 16)
    with pytest.raises(SystemExit):
        transfer.parse_arguments(["--output", "x", "--online", "--online-thresholds", "1.5"])


def test_session_three_directions_are_opt_in(transfer):
    options = ["--output", "results"]
    assert transfer.parse_arguments(options).directions == transfer.ORIGINAL_DIRECTIONS
    arguments = transfer.parse_arguments([*options, "--session-three", "20261216_table1_s3"])
    assert arguments.directions == ("session2_to_session3", "sessions12_to_session3")
    assert arguments.models == ("rf", "cnn")
    assert arguments.reference_seeds == 0
    assert arguments.weights == (10.0,)


def test_session_three_calibrates_once_and_updates_after_prediction(transfer, monkeypatch, tmp_path):
    experiment = small_experiment(transfer)
    first, second, calibration, test = np.split(np.arange(512), [212, 424, 488])
    experiment.domains.update(
        session1=first, session2=second, sessions12=np.r_[first, second], calibration=calibration, session3=test
    )
    experiment.point[calibration] = np.repeat(np.arange(8), 8)
    experiment.y[calibration] = np.repeat(np.arange(8), 8)
    experiment.pairs = experiment.pairs[~np.isin(experiment.pairs, calibration).any(axis=1)]
    experiment.point[test[:2]] = experiment.point[calibration[0]]
    experiment.pairs = experiment.pairs[:-1]  # The last two test taps have no pair.
    task = {
        "kind": "transfer",
        "boards": "ABC",
        "direction": "sessions12_to_session3",
        "model": "rf",
        "transform": "standardise",
        "draw": 0,
    }
    settings = transfer.Settings(S.Plan.quick_plan(), (), (10.0,))

    def select(view, rows, *args):
        np.testing.assert_array_equal(rows, np.r_[first, second])
        return {}, None, None, 0

    def fit(matrix, y, model, parameters, rows, seed, weights):
        np.testing.assert_array_equal(rows, np.r_[first, second, calibration])
        np.testing.assert_array_equal(weights[-len(calibration) :], 10)
        for group in (first, second, calibration):
            np.testing.assert_allclose(matrix[group].mean(axis=0), 0, atol=1e-12)

    predictions = []

    def predict(fitted, inputs, rows):
        np.testing.assert_array_equal(rows, test)
        predictions.append(inputs[rows])
        return np.eye(8)[experiment.y[rows]], np.arange(8)

    monkeypatch.setattr(S, "select_parameters", select)
    monkeypatch.setattr(transfer, "fit_sklearn", fit)
    monkeypatch.setattr(transfer, "predict", predict)
    unit = transfer.transfer_task(experiment, task, settings)
    initial, running = predictions
    np.testing.assert_allclose(initial[0], running[0])
    for index, row in enumerate(test):
        previous = experiment.matrix[np.r_[calibration, test[:index]]]
        np.testing.assert_allclose(running[index], (experiment.matrix[row] - previous.mean(0)) / previous.std(0))
    assert unit["n_test"] == 24 and unit["n_pairs"] == 11
    assert unit["inside"]["n_pairs"] == 5 and unit["outside"]["n_pairs"] == 6
    setup = {
        "session_three": "20261216_table1_s3",
        "weights": [10],
        "calibration_counts": {"ABC": [8] * 8},
        "notes": {"ABC": []},
    }
    transfer.session_three_report(tmp_path, setup, [unit])
    frame = pd.read_csv(tmp_path / "session_three.csv")
    assert set(frame.statistics) == {"initial", "running"}
    assert set(frame.band) == {"inside", "outside", "all", "other_points"}
    other = frame[frame.band == "other_points"]
    assert other.n_test.tolist() == [22, 22]
    assert other.n_pairs.tolist() == [10, 10]


SESSION_THREE = "20261216_table1_s3"
CALIBRATION_POINTS = [f"p{column:02}_{row:02}" for column in (13, 1, 5, 9) for row in (5, 1)]


def guided_experiment(transfer, calibration=CALIBRATION_POINTS, test_label="p13_01", test_size=2, paired=True):
    experiment = small_experiment(transfer)
    # Store the test rows first to check that the split follows recording order.
    labels = [test_label] * test_size + np.repeat(calibration, 8).tolist()
    stamps = ["120000"] * test_size + np.repeat([f"1100{i:02}" for i in range(len(calibration))], 8).tolist()
    sessions = [SESSION_THREE] * len(labels)
    experiment.taps = {"session": sessions, "take_label": labels, "take_stamp": stamps}
    experiment.sequence = transfer.recording_ranks(sessions, stamps)
    experiment.point = np.unique(labels, return_inverse=True)[1]
    experiment.pairs = np.array([[0, 1]]) if paired else np.empty((0, 2), dtype=int)
    return experiment


def test_double_tap_at_p13_01_ends_calibration_without_a_manual_cutoff(transfer, capsys):
    experiment = guided_experiment(transfer)
    transfer.add_session_three(experiment, SESSION_THREE)
    np.testing.assert_array_equal(experiment.domains["calibration"], np.arange(2, 66))
    np.testing.assert_array_equal(experiment.domains["session3"], [0, 1])
    assert "Later taps at calibration points: 2." in experiment.notes
    assert "Complete pairs: 1." in experiment.notes[0]
    warning = capsys.readouterr().err
    assert "Warning" in warning and "120000" in warning and "complete pair" in warning


@pytest.mark.parametrize(("size", "paired", "reason"), [(2, False, "2 loaded taps"), (4, True, "complete pair")])
def test_either_a_short_take_or_a_pair_ends_calibration(transfer, capsys, size, paired, reason):
    experiment = guided_experiment(transfer, test_size=size, paired=paired)
    transfer.add_session_three(experiment, SESSION_THREE)
    np.testing.assert_array_equal(experiment.domains["session3"], np.arange(size))
    assert reason in capsys.readouterr().err


def test_interrupted_calibration_keeps_repeated_takes_until_the_first_other_point(transfer, capsys):
    labels = [*CALIBRATION_POINTS[:3], *reversed(CALIBRATION_POINTS)]
    experiment = guided_experiment(transfer, labels, test_label="p00_00")
    transfer.add_session_three(experiment, SESSION_THREE)
    np.testing.assert_array_equal(experiment.domains["calibration"], np.arange(2, 90))
    np.testing.assert_array_equal(experiment.domains["session3"], [0, 1])
    # The first test take is the normal end of the calibration: no warning.
    assert "Warning" not in capsys.readouterr().err
    with pytest.raises(ValueError, match="p00_00 at 120000 is not a calibration point"):
        transfer.add_session_three(experiment, SESSION_THREE, last_stamp="120000")


def test_manual_cutoff_after_the_last_take_keeps_every_calibration_take(transfer):
    experiment = guided_experiment(transfer)
    experiment.boards = tuple("ABCD")
    transfer.add_session_three(experiment, SESSION_THREE, last_stamp="110008")
    np.testing.assert_array_equal(experiment.domains["calibration"], np.arange(2, 66))
    np.testing.assert_array_equal(experiment.domains["session3"], [0, 1])
    with pytest.raises(ValueError, match="missing guided calibration points"):
        transfer.add_session_three(experiment, SESSION_THREE, last_stamp="110006")
    for invalid in ("1108", "11000x", "246000"):
        with pytest.raises(ValueError, match="HHMMSS"):
            transfer.add_session_three(experiment, SESSION_THREE, last_stamp=invalid)


def test_skipped_calibration_point_only_excludes_the_affected_boards(transfer, tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    target = "20261216_table1_s3"
    dataset = make_dataset(
        boards=tuple("ABCD"),
        sessions=(transfer.SESSION_ONE, transfer.SESSION_TWO, target),
        conditions=("finger", "knuckle", "knuckle"),
    )
    points = [f"p{column:02}_{row:02}" for column in (1, 5, 9, 13) for row in (1, 5)]
    calibration = [
        np.flatnonzero((dataset.sessions == target) & (dataset.point == dataset.labels.index(label)))[0]
        for label in points
    ]
    rows = np.r_[np.arange(dataset.taps), np.repeat(calibration, 8)]
    raw = {key: values[rows] for key, values in dataset.raw.items()}
    raw["take_stamp"] = np.full(len(rows), "120000")
    raw["available_audio_D"] = raw["group"] != transfer.SESSION_ONE
    raw["take_label"][-64:] = np.repeat(points, 8)
    raw["take_stamp"][-64:] = np.repeat([f"11000{i}" for i in range(8)], 8)
    raw["tap_pair"][-64:] = -1
    raw["available_audio_D"][raw["take_stamp"] == "110002"] = False
    monkeypatch.setattr(S, "load_raw", lambda source: (raw, dataset.labels))
    options = [
        "--output",
        str(tmp_path),
        "--session-three",
        target,
        "--boards",
        "ABCD,ABC",
        "--directions",
        "session2_to_session3",
        "--draws",
        "1",
        "--cnn-epochs",
        "1",
        "--models",
        "cnn,logreg",
        "--transforms",
        "none",
        "--online",
        "--causal-taps",
        "8",
    ]
    assert transfer.main(options) == 0
    captured = capsys.readouterr()
    assert "110000, 110001, 110002" in captured.out
    for option in ("--transforms", "--causal-taps", "--online", "logreg"):
        assert f"ignores {option}" in captured.err
    setup = json.loads((tmp_path / "setup.json").read_text())
    assert not any(key.startswith("online") for key in setup)
    assert setup["calibration_counts"] == {"ABC": [8] * 8}
    report = (tmp_path / "report.md").read_text()
    assert "Skipped boards ABCD" in report and "p05_01" in report
    assert "Later taps at calibration points: 16." in report
    (unit,) = transfer.read_units(tmp_path)
    assert unit["model"] == "cnn" and unit["boards"] == "ABC"
    assert unit["n_test"] == unit["initial"]["n_test"] == 256
    assert unit["other_points"]["n_test"] == 240


# --------------------------------------------------------------------------- per-tap normalisation of the cnn


def test_the_cnn_time_inputs_follow_the_normalisation_with_the_standardisation(transfer):
    for normalisation, count in (("per-tap", 3), ("both", 5)):
        experiment = transfer.build_experiment(
            cnn_dataset(transfer, missing_time=0.1), with_windows=True, normalisation=normalisation
        )
        source, target = experiment.domains["session1"], experiment.domains["session2"]
        raw = transfer.model_inputs(experiment, "cnn", "none", source, target)
        assert raw["time"].shape == (len(experiment.y), count)
        standardised = transfer.model_inputs(experiment, "cnn", "standardise", source, target)
        assert standardised["time"].shape == (len(experiment.y), count) and standardised["time"].dtype == np.float32
        assert np.isfinite(standardised["time"]).all()
        for rows in (source, target):
            values = experiment.time[rows]
            observed = np.isfinite(values)
            expected = np.nan_to_num((values - np.nanmean(values, axis=0)) / np.nanstd(values, axis=0))
            np.testing.assert_allclose(standardised["time"][rows], expected, atol=1e-5)
            assert observed.any()
        # The online path has one time channel per column: it equals the running statistics of the batch path.
        taps = transfer.cnn_taps(experiment, target)
        assert taps.count.shape[1] == taps.mean.shape[1]
        orders = [np.arange(len(target))]
        expected = transfer.cnn_inputs(experiment, "standardise", experiment.ordered(source), target[orders[0]], "all")
        statistics = transfer.RunningStatistics.empty(1, taps.count.shape[1])
        for position in range(len(target)):
            batch = taps.inputs(np.array([position]), *statistics.mean_scale())
            assert batch["time"].shape == (1, count)
            if position:
                np.testing.assert_allclose(batch["time"][0], expected["time"][target[position]], rtol=1e-5, atol=1e-5)
            statistics.update(taps.count[[position]], taps.mean[[position]], taps.m2[[position]], np.ones(1))


def test_a_small_cnn_run_trains_with_the_per_tap_time_inputs(transfer, tmp_path):
    pytest.importorskip("torch")
    experiment = transfer.build_experiment(cnn_dataset(transfer), with_windows=True, normalisation="per-tap")
    source, target = experiment.domains["session1"], experiment.domains["session2"]
    settings = transfer.Settings(S.Plan(cnn_epochs=1), (), (), (), cnn_width=1.0, cnn_learning_rate=0.01)
    inputs = transfer.model_inputs(experiment, "cnn", "standardise", source, target)
    fitted = transfer.fit_cnn(experiment, settings, inputs, source, seed=1)
    scores, classes = transfer.predict(fitted, inputs, target)
    assert scores.shape == (len(target), 8) and classes.tolist() == list(range(8))
