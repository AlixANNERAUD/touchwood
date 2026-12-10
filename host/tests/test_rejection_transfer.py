"""The rejection threshold from one session, applied to another session."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sweep_data import make_dataset

from touchwood import sweep as S

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PLAN = S.Plan(outer_folds=3, inner_folds=2, seeds=(0,), quick=True, save_scores=True)
HELD_OUT_PLAN = S.Plan(outer_folds=3, inner_folds=2, seeds=(0,), quick=True, save_scores=True, test_session="s2")
CONFIGURATION = S.Configuration(("A",), "microphone", False, (4, 2), "knn")


def load_script(name):
    specification = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rejection():
    return load_script("rejection_transfer")


def write_results(folder, dataset, plan):
    for unit in S.build_units([CONFIGURATION], plan, dataset):
        S.write_result(unit.path(folder), S.evaluate_unit(dataset, unit, plan))


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    """Cross-validation of each session alone, and one held-out session."""
    root = tmp_path_factory.mktemp("rejection")
    for seed, session in enumerate(("s1", "s2")):
        dataset = make_dataset(seed=seed, boards=("A",), sessions=(session,), conditions=("knuckle",))
        write_results(root / f"within-{session}", dataset, PLAN)
    both = make_dataset(boards=("A",), sessions=("s1", "s2"), conditions=("knuckle", "knuckle"))
    write_results(root / "test-s2", both, HELD_OUT_PLAN)
    write_results(root / "within-both", both, PLAN)
    return root


def test_border_distance(rejection):
    assert rejection.border_distance("p00_00") == 35
    assert rejection.border_distance("p03_00") == 5  # x = 35 cm, border at 40 cm
    assert rejection.border_distance("p04_01") == 5  # x = 45 cm
    assert rejection.border_distance("p02_03") == 5  # y = 35 cm


def test_threshold_rejects_the_target_share_and_shifts_with_the_data(rejection):
    confidence = np.linspace(0.0, 1.0, 101)
    threshold = rejection.threshold_for(confidence, 0.2)
    items = rejection.Items(confidence, confidence >= 0.5, np.ones(101, dtype=bool))
    rejected, accuracy = rejection.kept_accuracy(items, threshold)
    assert rejected == pytest.approx(0.2, abs=0.01)
    assert accuracy == pytest.approx(51 / 81)
    shifted = rejection.Items(confidence / 2, items.correct, items.outside)
    assert rejection.kept_accuracy(shifted, threshold)[0] == pytest.approx(0.4, abs=0.01)


def test_expected_calibration_error(rejection):
    confidence = np.full(10, 0.75)
    correct = np.arange(10) < 5  # accuracy 0.5
    assert rejection.expected_calibration_error(confidence, correct) == pytest.approx(0.25)
    assert rejection.expected_calibration_error(np.ones(4), np.ones(4, dtype=bool)) == 0


def test_report_from_result_files(rejection, folders, tmp_path):
    names = ["within-s1", "within-s2", "test-s2"]
    assert rejection.main([*(str(folders / name) for name in names), "--output", str(tmp_path)]) == 0
    thresholds = pd.read_csv(tmp_path / "thresholds.csv")
    assert set(thresholds.source) == {"s1"} and set(thresholds.target) == {"s2"}
    assert set(thresholds.level) == {"pair", "tap"} and set(thresholds.population) == {"all", "outside"}
    assert len(thresholds) == 2 * 2 * 3
    pairs = pd.read_csv(tmp_path / "calibration.csv").set_index(["level", "population"])["items"]
    assert pairs["tap", "all"] == 2 * pairs["pair", "all"] == 256
    assert (tmp_path / "coverage.png").stat().st_size > 0
    assert "Threshold from the training session" in (tmp_path / "report.md").read_text()


def test_cross_validation_with_two_sessions_is_refused(rejection, folders):
    with pytest.raises(ValueError, match="one session"):
        rejection.read_directions([folders / "within-both", folders / "test-s2"])


def test_a_missing_training_session_is_refused(rejection, folders):
    with pytest.raises(ValueError, match="each of the two sessions"):
        rejection.read_directions([folders / "within-s2", folders / "test-s2"])


def test_features_are_standardised_in_each_session():
    standardised = load_script("standardised_scores")
    matrix = np.array([[1.0, 5.0], [3.0, 5.0], [10.0, np.nan], [30.0, 7.0], [99.0, 99.0]])
    sessions = np.array(["a", "a", "b", "b", "b"])
    out = standardised.standardise_per_session(matrix, sessions, np.arange(4))
    assert out[:4, 0].tolist() == [-1.0, 1.0, -1.0, 1.0]
    assert out[:2, 1].tolist() == [0.0, 0.0]
    assert np.isnan(out[2, 1]) and out[3, 1] == 0.0
    assert out[4].tolist() == [99.0, 99.0]
