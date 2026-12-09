"""Helpers of the session-transfer experiment: calibration draws, per-domain transforms, layout."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from touchwood import sweep as S
from touchwood.features import audio_features, imu_features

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
    return transfer.Experiment(matrix, y, point, pairs, domains, layout, ["a note"])


def test_a_small_run_writes_every_unit_and_the_report(transfer, tmp_path):
    experiment = small_experiment(transfer)
    plan = S.Plan.quick_plan()
    tasks = transfer.build_tasks(
        experiment,
        plan,
        directions=("session1_to_session2",),
        transforms=("none", "level"),
        models=("logreg",),
        draws=2,
        reference_seeds=1,
    )
    assert sum(t["kind"] == "reference" for t in tasks) == 3
    failed = transfer.run_tasks(tasks, 1, (experiment, plan, (1, 2), (1.0, 5.0), tmp_path), log=lambda _: None)
    assert failed == []
    units = transfer.read_units(tmp_path)
    assert len(units) == len(tasks)
    first = next(u for u in units if u["kind"] == "transfer")
    assert [(f["shots"], f["weight"]) for f in first["few_shot"]] == [(1, 1.0), (1, 5.0), (2, 1.0), (2, 5.0)]
    assert all(f["n_calibration"] == 8 * f["shots"] for f in first["few_shot"])
    assert all(f["n_test"] == 256 - 2 * 8 * f["shots"] for f in first["few_shot"])
    # The level normalisation removes the shift between the sessions.
    level = [u["single"] for u in units if u["kind"] == "transfer" and u["transform"] == "level"]
    none = [u["single"] for u in units if u["kind"] == "transfer" and u["transform"] == "none"]
    assert min(level) > max(none)
    setup = {"data": "small", "quick": True, "draws": 2, "reference_seeds": 1, "domain_taps": {}, "notes": []}
    (tmp_path / "setup.json").write_text(json.dumps(setup))
    report = transfer.write_report(tmp_path).read_text()
    assert "laptop check" in report and "level normalisation per board" in report
    assert (tmp_path / "few_shot.png").exists() and (tmp_path / "few_shot.csv").exists()
    # A second run finds every unit done.
    messages = []
    transfer.run_tasks(tasks, 1, (experiment, plan, (1, 2), (1.0, 5.0), tmp_path), log=messages.append)
    assert f"{len(tasks)} already done, 0 to run" in messages[0]


def test_check_setup_stops_on_other_draws_or_seeds(transfer, tmp_path):
    setup = {"data": "data/raw", "quick": False, "draws": 10, "shots": [1, 2], "weights": [1.0], "reference_seeds": 3}
    transfer.check_setup(tmp_path, setup)
    transfer.check_setup(tmp_path, dict(setup))
    with pytest.raises(ValueError, match="draws"):
        transfer.check_setup(tmp_path, {**setup, "draws": 2})
    with pytest.raises(ValueError, match="reference_seeds"):
        transfer.check_setup(tmp_path, {**setup, "reference_seeds": 1})


def test_report_only_without_setup_returns_error(transfer, tmp_path, capsys):
    assert transfer.main(["--report-only", "--output", str(tmp_path / "missing")]) == 2
    assert "cannot write the report" in capsys.readouterr().err
