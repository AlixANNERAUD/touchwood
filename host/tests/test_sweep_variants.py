"""The training band and the saved fits of the sweep."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from sweep_data import make_dataset, margined

from touchwood import sweep as S

PLAN = S.Plan(outer_folds=3, inner_folds=2, seeds=(0,), quick=True, save_scores=True)
BAND_PLAN = replace(PLAN, train_exclude_band=5.0)


@pytest.fixture(scope="module")
def dataset():
    return make_dataset(conditions=("knuckle",))


def sweep_script():
    path = Path(__file__).parents[1] / "scripts" / "sweep.py"
    spec = importlib.util.spec_from_file_location("sweep_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_border_distance_agrees_with_the_zones_of_the_points():
    assert S.border_distance_cm("p03_00", (4, 2)) == 5  # x = 35 cm, the border is at 40 cm
    assert S.border_distance_cm("p04_00", (4, 2)) == 5  # x = 45 cm
    assert S.border_distance_cm("p00_00", (4, 2)) == 35  # the table edge is not a border
    assert S.border_distance_cm("p01_03", (4, 2)) == 5  # y = 35 cm, the border is at 40 cm
    assert S.border_distance_cm("p05_05", (4, 2)) == 15  # x = 55 cm, y = 55 cm
    assert S.border_distance_cm("p00_00", (1, 1)) == float("inf")
    columns, rows = S.POINT_GRID
    for zones in [(4, 2), (8, 4)]:
        for column in range(columns):
            for row in range(rows):
                x, y = 5 + 10 * column, 5 + 10 * row
                zone = int(y // (80 / zones[1])) * zones[0] + int(x // (160 / zones[0]))
                assert S.zone_of_label(f"p{column:02d}_{row:02d}", S.POINT_GRID, zones) == zone


def test_the_training_band_leaves_the_test_taps_and_the_inner_test_folds(dataset, monkeypatch):
    configuration = S.Configuration(("A", "B"), "both", False, (4, 2), "logreg")
    unit = S.Unit(configuration, 0, 1)
    calls = []

    def record(data, parameters, train, test, seed, plan, **options):
        calls.append((train.copy(), test.copy()))
        return S.sklearn_fit_predict(data, parameters, train, test, seed, plan, **options)

    monkeypatch.setitem(S.LEARNERS, "logreg", record)
    plain = S.evaluate_unit(dataset, unit, PLAN)
    plain_calls = calls.copy()
    calls.clear()
    banded = S.evaluate_unit(dataset, unit, BAND_PLAN)

    distances = np.array([S.border_distance_cm(label, (4, 2)) for label in dataset.labels])[dataset.point]
    assert len(calls) == len(plain_calls)
    for (train, test), (plain_train, plain_test) in zip(calls, plain_calls):
        np.testing.assert_array_equal(test, plain_test)
        np.testing.assert_array_equal(train, plain_train[distances[plain_train] > 5])
    assert (distances[calls[-1][1]] == 5).any()
    assert banded["n_train"] == (distances[plain_calls[-1][0]] > 5).sum() < plain["n_train"]
    assert banded["train_exclude_band"] == 5 and "train_exclude_band" not in plain
    for key in ("point", "tap", "zone"):
        assert banded["test_scores"][key] == plain["test_scores"][key]


def test_a_restart_rejects_another_training_band(dataset, tmp_path):
    unit = S.Unit(S.Configuration(("A",), "microphone", False, (4, 2), "knn"), 0, 0)
    S.write_result(unit.path(tmp_path), S.evaluate_unit(dataset, unit, BAND_PLAN))
    selection = dataset.tap_selection
    assert S.pending_units([unit], tmp_path, tap_selection=selection, plan=BAND_PLAN) == ([], 1)
    for plan in (PLAN, replace(PLAN, train_exclude_band=15.0)):
        with pytest.raises(S.TrainBandMismatch):
            S.pending_units([unit], tmp_path, tap_selection=selection, plan=plan)


def test_the_command_line_checks_the_training_band(dataset, tmp_path, monkeypatch, capsys):
    script = sweep_script()
    monkeypatch.setattr(S, "load_raw", lambda source: (dataset.raw, dataset.labels))
    arguments = ["--output", str(tmp_path), "--quick", "--models", "knn", "--boards", "A", "--list"]
    assert script.main([*arguments, "--train-exclude-band", "5"]) == 0
    assert script.main([*arguments, "--train-exclude-band", "35"]) == 2
    assert "removes every tap" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        script.main([*arguments, "--train-exclude-band", "0"])
    with pytest.raises(SystemExit):
        script.main([*arguments, "--save-fits", str(tmp_path), "--cnn-backend", "keras"])
    plan = script.plan_from(script.parse_arguments(["--save-fits", str(tmp_path)]))
    assert plan.save_scores and plan.save_fits == str(tmp_path.resolve())


def test_a_saved_fit_holds_the_test_taps_in_the_order_of_the_scores(tmp_path):
    torch = pytest.importorskip("torch")
    from touchwood.torch_cnn import TouchwoodCNN, tensor_inputs

    dataset = margined(make_dataset(boards=("A", "B"), conditions=("knuckle",)))
    unit = S.Unit(S.Configuration(("A", "B"), "both", True, (4, 2), "cnn"), 0, 0)
    plan = replace(PLAN, cnn_epochs=2, inner_folds=0, cnn_widths=(0.5,), cnn_learning_rates=(0.003,))
    fits = tmp_path / "fits"
    plan = replace(plan, save_fits=str(fits))
    result = S.evaluate_unit(dataset, unit, plan)

    directory = fits / unit.key
    assert sorted(path.name for path in directory.iterdir()) == [
        "calibration.npz",
        "fit.pt",
        "result.json",
        "test.npz",
    ]
    assert json.loads((directory / "result.json").read_text())["test_scores"] == result["test_scores"]
    fit = torch.load(directory / "fit.pt", weights_only=True)
    model = TouchwoodCNN(**fit["construction"]).eval()
    model.load_state_dict(fit["weights"])
    with np.load(directory / "test.npz") as test, torch.inference_mode():
        scores = model(tensor_inputs(dict(test)))["zone"].softmax(dim=1) @ fit["class_to_zone"]
    assert len(scores) == result["n_test"] == len(result["test_scores"]["zone"])
    np.testing.assert_allclose(scores.numpy(), result["test_scores"]["scores"], atol=1e-3)

    assert S.has_required_scores(result, plan)
    (directory / "result.json").unlink()
    assert not S.has_required_scores(result, plan)


def test_the_int8_result_keeps_the_format_of_the_saved_scores(dataset):
    pytest.importorskip("torch")
    from touchwood.torch_export import int8_result

    unit = S.Unit(S.Configuration(("A", "B"), "both", False, (4, 2), "logreg"), 0, 0)
    result = S.evaluate_unit(dataset, unit, PLAN)
    scores = np.asarray(result["test_scores"]["scores"])

    same = int8_result(result, scores, scores)
    for key in ("accuracy", "balanced_accuracy", "double_tap_accuracy", "single_tap_accuracy_on_pairs"):
        assert same[key] == pytest.approx(result[key], abs=1e-12)
    assert same["confusion_matrix"] == result["confusion_matrix"]

    other = int8_result(result, scores, np.roll(scores, 1, axis=1))
    assert set(other["test_scores"]) == set(result["test_scores"])
    assert other["test_scores"]["scores"] == np.roll(scores, 1, axis=1).tolist()
    assert other["quantisation"] == "int8" and other["float_accuracy"] == result["accuracy"]
    assert other["accuracy"] < result["accuracy"]
    with pytest.raises(ValueError, match="does not give the stored test scores"):
        int8_result(result, scores[::-1], scores)
