"""Statistics, standardisation and accuracies of the single-board training script."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_single_board.py"


@pytest.fixture(scope="module")
def training():
    specification = importlib.util.spec_from_file_location("train_single_board", SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def inputs(taps=6):
    rng = np.random.default_rng(1)
    imu = rng.normal(size=(taps, 1, 100, 6)) * [700, 500, 1500, 60, 120, 11] + [-50, 150, -8300, 20, 30, 50]
    return {
        "audio_B": rng.normal(size=(taps, 1, 800, 1)).astype(np.float32),
        "loge_B": rng.uniform(0.7, 1.0, (taps, 1)).astype(np.float32),
        "imu_B": imu.astype(np.float32),
    }


def test_statistics_use_the_training_rows_only_and_standardise_each_channel(training):
    values = inputs()
    rows = np.array([0, 2, 3, 5])
    statistics = training.channel_statistics(values, "B", rows)
    assert statistics["channels"] == ["imu_0", "imu_1", "imu_2", "imu_3", "imu_4", "imu_5", "loge"]
    assert (statistics["taps"], statistics["imu_samples_per_tap"]) == (4, 100)
    np.testing.assert_allclose(statistics["mean"][:6], values["imu_B"][rows].astype(float).mean(axis=(0, 1, 2)))
    np.testing.assert_allclose(statistics["variance"][6], values["loge_B"][rows].astype(float).var())

    scaled = training.standardised(values, "B", statistics)
    assert scaled["audio_B"] is values["audio_B"]
    assert scaled["imu_B"].dtype == np.float32 and scaled["loge_B"].dtype == np.float32
    np.testing.assert_allclose(scaled["imu_B"][rows].mean(axis=(0, 1, 2)), 0.0, atol=1e-5)
    np.testing.assert_allclose(scaled["imu_B"][rows].std(axis=(0, 1, 2)), 1.0, atol=1e-5)
    np.testing.assert_allclose(scaled["loge_B"][rows].mean(), 0.0, atol=1e-5)
    np.testing.assert_allclose(scaled["loge_B"][rows].std(), 1.0, atol=1e-5)
    # The other rows use the same statistics.
    expected = (values["loge_B"][1] - statistics["mean"][6]) / np.sqrt(statistics["variance"][6])
    np.testing.assert_allclose(scaled["loge_B"][1], expected, rtol=1e-6)
    assert values["imu_B"].mean() < -1000  # the inputs of the caller do not change


def test_accuracies_count_complete_pairs_and_the_taps_outside_the_band(training):
    y = np.array([0, 0, 1, 1, 2, 2, 3])
    rows = np.array([1, 2, 3, 5, 6])
    scores = np.eye(4)[[0, 0, 1, 3, 3]] * 0.6 + 0.1
    pairs = np.array([[0, 1], [2, 3], [4, 5]])
    result = training.accuracies(scores, rows, y, pairs, outside=np.array([2, 3, 6]))
    # Row 2 has the true zone 1 and the prediction 0. Row 5 has the true zone 2 and the prediction 3.
    assert (result["single"], result["n_test"]) == (0.6, 5)
    # Only the pair of the rows 2 and 3 is complete. Its mean score is a tie that the first zone wins.
    assert (result["double"], result["n_pairs"]) == (0.0, 1)
    assert (result["band_single"], result["band_n_test"], result["band_n_pairs"]) == (pytest.approx(2 / 3), 3, 1)


def test_rust_statistics_file_holds_the_seven_channels(training):
    statistics = {"taps": 12, "mean": [1.5, 2, 3, 4, 5, 6, 0.875], "variance": [1, 2, 3, 4, 5, 6, 0.0025]}
    summary = {"board": "B", "session": "s2", "extra_training_sessions": [], "width": 1.0, "seed": 0}
    text = training.rust_statistics(statistics, summary)
    assert (
        "pub const TRAINING_MEAN: [f64; 7] = [\n    1.5,\n    2.0,\n    3.0,\n    4.0,\n    5.0,\n    6.0,\n    0.875,\n];"
        in text
    )
    assert "pub const TRAINING_VARIANCE: [f64; 7] = [\n    1.0,\n" in text
    assert text.endswith("    0.0025,\n];\n")
    assert "Board B, session s2, 12 taps, width 1, seed 0." in text


def test_time_statistics_ignore_the_taps_without_a_shared_time(training):
    time = np.array([[1.0], [np.nan], [3.0], [100.0]])
    statistics = training.time_statistics(time, np.array([0, 1, 2]))
    assert statistics == {"mean": [2.0], "variance": [1.0]}
    scaled = training.standardised_time(time, statistics)
    assert scaled.dtype == np.float32
    # A tap without a time gets 0, the mean.
    np.testing.assert_allclose(scaled[:, 0], [-1.0, 0.0, 1.0, 98.0])
    # A constant time difference keeps the scale 1.
    assert training.time_statistics(np.full((4, 1), 2.5), np.arange(4)) == {"mean": [2.5], "variance": [1.0]}


def test_rust_statistics_file_of_two_boards_has_one_row_for_each_board(training):
    board = {"mean": [1.5, 2, 3, 4, 5, 6, 0.875], "variance": [1, 2, 3, 4, 5, 6, 0.0025]}
    statistics = {
        "boards": ["A", "B"],
        "taps": 12,
        "board_statistics": {"A": board, "B": {**board, "mean": [9, 2, 3, 4, 5, 6, 0.5]}},
        "time": {"mean": [0.25], "variance": [1.5]},
    }
    summary = {"board": "AB", "session": "s2", "extra_training_sessions": ["s3"], "width": 1.0, "seed": 0}
    text = training.rust_statistics(statistics, summary)
    assert "Boards AB, session s2, s3, 12 taps, width 1, seed 0." in text
    assert "pub const BOARDS: usize = 2;" in text
    assert "pub const TRAINING_MEAN: [[f64; 7]; BOARDS] = [\n    [\n        1.5,\n" in text
    assert "        0.875,\n    ],\n    [\n        9.0,\n" in text
    assert "pub const TIME_MEAN: [f64; BOARDS - 1] = [\n    0.25,\n];" in text
    assert text.endswith("pub const TIME_VARIANCE: [f64; BOARDS - 1] = [\n    1.5,\n];\n")
