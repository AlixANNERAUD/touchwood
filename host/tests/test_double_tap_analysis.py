"""Scores of the test taps in the result files, and the analysis of the double tap."""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest
from sweep_data import make_dataset

from touchwood import sweep as S

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PLAN = S.Plan(outer_folds=3, inner_folds=2, seeds=(0, 1), quick=True)
SCORED_PLAN = S.Plan(outer_folds=3, inner_folds=2, seeds=(0, 1), quick=True, save_scores=True)


def load_script(name):
    specification = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def analysis():
    return load_script("double_tap_analysis")


@pytest.fixture(scope="module")
def dataset():
    return make_dataset(boards=("A",), conditions=("knuckle",))


def knn_units(dataset, plan):
    configuration = S.Configuration(("A",), "microphone", False, (4, 2), "knn")
    return S.build_units([configuration], plan, dataset)


def rows_of_tap_scores(dataset, stored):
    """The dataset row of each stored tap, found by session, take stamp and tap number only."""
    lookup = {
        (dataset.sessions[row], dataset.raw["take_stamp"][row], dataset.raw["tap_number"][row]): row
        for row in range(dataset.taps)
    }
    assert len(lookup) == dataset.taps
    return [lookup[key] for key in zip(stored["session"], stored["take_stamp"], stored["tap"])]


def make_unit(analysis, points, zones, probabilities, *, fold=0, seed=0, sessions=None, pairs=None, kind="probability"):
    """A unit of scores with the given tap points, true zones and probabilities."""
    n = len(points)
    return analysis.UnitScores(
        configuration="A-microphone-notime-4x2-knn",
        model="knn",
        seed=seed,
        fold=fold,
        kind=kind,
        scores=np.asarray(probabilities, dtype=float),
        zone=np.asarray(zones, dtype=int),
        point=np.asarray(points, dtype=str),
        session=np.asarray(sessions if sessions is not None else ["s"] * n, dtype=str),
        take_label=np.full(n, "take"),
        take_stamp=np.full(n, "1"),
        tap_pair=np.asarray(pairs if pairs is not None else [-1] * n, dtype=int),
    )


# --------------------------------------------------------------------------- the result files


def test_the_scores_round_trip_through_the_result_file(analysis, dataset, tmp_path):
    unit = knn_units(dataset, SCORED_PLAN)[0]
    result = S.evaluate_unit(dataset, unit, SCORED_PLAN)
    S.write_result(unit.path(tmp_path), result)
    stored = S.read_result(unit.path(tmp_path))["test_scores"]
    count = result["n_test"]
    for column in ("session", "take_label", "take_stamp", "tap", "point", "tap_pair", "zone", "scores"):
        assert len(stored[column]) == count
    scores = np.asarray(stored["scores"])
    assert scores.shape == (count, 8) and stored["n_zones"] == 8 and stored["score_kind"] == "probability"
    assert np.array_equal(scores, np.round(scores, 4))
    assert np.allclose(scores.sum(axis=1), 1.0, atol=1e-3)
    # The identity of a tap: its place in its take, its tap point and the pair it belongs to.
    rows = rows_of_tap_scores(dataset, stored)
    assert len(set(rows)) == count
    data = dataset.for_configuration(unit.configuration)
    outer = data.rows
    _, test_rows = S.make_folds(data.y[outer], data.groups[outer], 3, unit.seed)[unit.fold]
    assert sorted(rows) == sorted(outer[test_rows])  # exactly the test taps of the unit, in the stored order
    assert min(stored["tap_pair"]) >= 0
    # The stored zones are the true zones, and the analysis reads the file back.
    read = analysis.unit_from_result(S.read_result(unit.path(tmp_path)))
    assert np.array_equal(read.scores, scores) and read.fold == unit.fold
    assert len(analysis.find_pairs(read)) == result["n_double_tap_pairs"] > 0


def test_a_run_without_the_option_keeps_the_format(dataset):
    unit = knn_units(dataset, PLAN)[0]
    plain = S.evaluate_unit(dataset, unit, PLAN)
    scored = S.evaluate_unit(dataset, unit, SCORED_PLAN)
    assert "test_scores" not in plain
    assert set(scored) - set(plain) == {"test_scores"}
    for key in ("accuracy", "double_tap_accuracy", "n_double_tap_pairs", "chosen_parameters"):
        assert scored[key] == plain[key]


def test_a_unit_without_pairs_keeps_its_scores(dataset, monkeypatch):
    monkeypatch.setattr(dataset, "pairs", np.empty((0, 2), dtype=int))
    unit = knn_units(dataset, SCORED_PLAN)[0]
    result = S.evaluate_unit(dataset, unit, SCORED_PLAN)
    assert result["n_double_tap_pairs"] == 0 and len(result["test_scores"]["scores"]) == result["n_test"]


def test_the_scores_of_a_missing_zone_and_of_margins(dataset):
    data = dataset.for_configuration(S.Configuration(("A",), "microphone", False, (4, 2), "linsvm"))
    test = np.arange(3)
    margins = np.array([[2.0, -1.0], [0.5, 0.25], [-3.0, 3.0]])
    stored = S.tap_scores(
        dataset, data, test, S.ScoredPrediction(np.array([2, 7, 7]), np.array([2, 7]), margins, "decision_function")
    )
    scores = np.asarray(stored["scores"])
    assert stored["score_kind"] == "decision_function"
    assert np.array_equal(scores[:, [2, 7]], margins)
    assert np.allclose(scores[:, 0], margins.min(axis=1) - 1.0)
    probabilities = S.tap_scores(
        dataset, data, test, S.ScoredPrediction(np.array([2, 7, 7]), np.array([2, 7]), np.full((3, 2), 0.5))
    )
    assert np.asarray(probabilities["scores"])[:, [0, 1, 3]].sum() == 0.0


def test_a_result_without_scores_runs_again_when_the_scores_are_wanted(dataset, tmp_path):
    units = knn_units(dataset, PLAN)
    S.run(dataset, units, PLAN, tmp_path, log=lambda _: None)
    assert S.pending_units(units, tmp_path, tap_selection=dataset.tap_selection, plan=PLAN)[0] == []
    todo, done = S.pending_units(units, tmp_path, tap_selection=dataset.tap_selection, plan=SCORED_PLAN)
    assert (len(todo), done) == (len(units), 0)
    S.run(dataset, units, SCORED_PLAN, tmp_path, log=lambda _: None)
    assert all("test_scores" in S.read_result(unit.path(tmp_path)) for unit in units)
    assert S.pending_units(units, tmp_path, tap_selection=dataset.tap_selection, plan=SCORED_PLAN)[0] == []
    assert S.pending_units(units, tmp_path, tap_selection=dataset.tap_selection, plan=PLAN)[0] == []


def test_the_summary_reads_results_with_and_without_scores(dataset, tmp_path):
    summarise = load_script("summarise_sweep")
    units = knn_units(dataset, PLAN)
    S.run(dataset, units[:3], PLAN, tmp_path / "old", log=lambda _: None)
    S.run(dataset, units[3:], SCORED_PLAN, tmp_path / "new", log=lambda _: None)
    frame = summarise.read_units([tmp_path / "old", tmp_path / "new"])
    assert len(frame) == len(units) and frame["double_tap_accuracy"].notna().all()


def test_the_stored_zone_and_tap_match_the_dataset_row_of_each_tap(dataset):
    unit = knn_units(dataset, SCORED_PLAN)[1]
    stored = S.evaluate_unit(dataset, unit, SCORED_PLAN)["test_scores"]
    data = dataset.for_configuration(unit.configuration)
    for row, tap, point, zone, pair, label in zip(
        rows_of_tap_scores(dataset, stored),
        stored["tap"],
        stored["point"],
        stored["zone"],
        stored["tap_pair"],
        stored["take_label"],
    ):
        assert dataset.raw["tap_number"][row] == tap
        assert dataset.labels[dataset.point[row]] == point
        assert data.y[row] == zone
        assert dataset.raw["tap_pair"][row] == pair and dataset.raw["take_label"][row] == label


def test_the_tap_number_does_not_change_with_the_filters():
    full = make_dataset(boards=("A",), conditions=("knuckle", "screwdriver_handle"))
    raw = {key: value for key, value in full.raw.items() if key != "tap_number"}
    assert full.taps == 512
    for options in ({"conditions": ("screwdriver_handle",)}, {"min_confidence": "high"}):
        filtered = S.Dataset(dict(raw), full.labels, source="test", **options)
        assert 0 < filtered.taps < full.taps
        assert "tap_number" not in raw  # the caller's dictionary is not changed
        lookup = {
            (full.sessions[row], full.raw["take_stamp"][row], full.raw["tap_number"][row]): row
            for row in range(full.taps)
        }
        for row in range(filtered.taps):
            key = (filtered.sessions[row], filtered.raw["take_stamp"][row], filtered.raw["tap_number"][row])
            assert np.array_equal(filtered.raw["audio_A"][row], full.raw["audio_A"][lookup[key]])
        assert set(filtered.raw["tap_number"]) <= set(full.raw["tap_number"])


def test_the_linear_svm_stores_margins(dataset):
    configuration = S.Configuration(("A",), "microphone", False, (4, 2), "linsvm")
    unit = S.build_units([configuration], SCORED_PLAN, dataset)[0]
    stored = S.evaluate_unit(dataset, unit, SCORED_PLAN)["test_scores"]
    assert stored["score_kind"] == "decision_function"
    assert not np.allclose(np.asarray(stored["scores"]).sum(axis=1), 1.0)


def test_the_mean_fusion_equals_the_double_tap_accuracy_of_the_sweep(analysis, dataset):
    configuration = S.Configuration(("A",), "microphone", False, (4, 2), "logreg")
    for unit in S.build_units([configuration], SCORED_PLAN, dataset)[:3]:
        result = S.evaluate_unit(dataset, unit, SCORED_PLAN)
        items = analysis.collect_items([analysis.unit_from_result(result)])
        assert len(items.truth) == result["n_double_tap_pairs"]
        # The files round the scores to 4 decimals: a tie of the rounded scores can change one pair.
        difference = abs(analysis.fusion_accuracies(items)["mean"] - result["double_tap_accuracy"])
        assert difference <= 2 / len(items.truth)


# --------------------------------------------------------------------------- the fusions


def test_the_fusions_on_small_arrays(analysis):
    taps = np.array([[[0.6, 0.4, 0.0], [0.0, 0.5, 0.5]], [[0.9, 0.1, 0.0], [0.2, 0.7, 0.1]]])
    assert np.allclose(analysis.fuse_mean(taps), [[0.3, 0.45, 0.25], [0.55, 0.4, 0.05]])
    assert analysis.fuse_mean(taps).argmax(axis=1).tolist() == [1, 0]
    # The product fuses the log probabilities: pair 1 gives the class 1 (0.2 against 0.0 floored), pair 2 the class 0.
    product = analysis.fuse_product(taps)
    assert np.allclose(product.sum(axis=1), 1.0)
    assert product.argmax(axis=1).tolist() == [1, 0]
    # The tap with the higher top probability decides.
    chosen = analysis.fuse_max_confidence(taps)
    assert np.array_equal(chosen, taps[[0, 1], [0, 0]])
    assert analysis.fuse_max_confidence(taps).argmax(axis=1).tolist() == [0, 0]


def test_the_product_gives_a_zero_probability_the_floor_and_no_veto(analysis):
    taps = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    product = analysis.fuse_product(taps)
    assert np.isfinite(product).all() and np.allclose(product.sum(), 1.0)
    # The classes 0 and 1 each have one zero and one one: they tie. The class 2 has two zeros and loses.
    assert product[0, 2] < product[0, 0] and product[0, 0] == pytest.approx(product[0, 1])
    # A zero that is the only evidence against the class 0 does not outvote a certain tap.
    taps = np.array([[[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]])
    assert analysis.fuse_product(taps).argmax() == 2
    assert np.isfinite(analysis.log_floor(np.zeros((1, 3)))).all()


def test_the_temperature_changes_the_confidence_and_not_the_order(analysis):
    taps = np.array([[[0.7, 0.2, 0.1], [0.5, 0.3, 0.2]]])
    flat = analysis.scale_temperature(taps, 10.0)
    sharp = analysis.scale_temperature(taps, 0.1)
    assert flat.max() < taps.max() < sharp.max() + 1e-12
    assert np.array_equal(flat.argmax(axis=2), taps.argmax(axis=2))
    assert np.allclose(analysis.scale_temperature(taps, np.array([10.0])), flat)
    assert np.allclose(analysis.scale_temperature(taps, 1.0), taps, atol=1e-3)
    assert analysis.fuse(taps, "temperature", 2.0).shape == (1, 3)
    with pytest.raises(ValueError):
        analysis.fuse(taps, "median")


def test_the_majority_vote_and_its_tie(analysis):
    taps = np.array(
        [
            [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.5, 0.4, 0.1]],  # two votes for 0
            [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]],  # three votes: the mean decides
        ]
    )
    assert analysis.majority_vote(taps).tolist() == [0, 1]


# --------------------------------------------------------------------------- the third tap


def test_the_third_tap_comes_from_the_same_point_of_the_same_unit(analysis):
    points = ["p1", "p1", "p1", "p1", "p2", "p2", "p1"]
    sessions = ["s", "s", "s", "s", "s", "s", "t"]
    unit = make_unit(analysis, points, [0] * 7, np.full((7, 2), 0.5), sessions=sessions, pairs=[0, 0, -1, -1, 4, 4, -1])
    pairs = analysis.find_pairs(unit)
    assert pairs.tolist() == [[0, 1], [4, 5]]
    # Rows 2 and 3 are the only other taps of the point p1 in the session s: not row 4, 5 (another point), not row 6 (another session).
    assert analysis.third_tap_candidates(unit, pairs[0]).tolist() == [2, 3]
    assert analysis.third_tap_candidates(unit, pairs[1]).tolist() == []


def test_the_third_tap_never_comes_from_the_training_part(analysis):
    # One point is split on purpose over two folds of the same seed. The tap of the other fold is a training tap.
    first = make_unit(analysis, ["p1", "p1", "p1"], [0, 0, 0], np.eye(2)[[0, 0, 0]], fold=0, pairs=[0, 0, -1])
    second = make_unit(analysis, ["p1", "p1"], [0, 0], np.eye(2)[[1, 1]], fold=1)
    items = analysis.collect_items([first, second])
    assert len(items.thirds) == 1 and len(items.thirds[0]) == 1
    assert np.array_equal(items.thirds[0], [[1.0, 0.0]])  # the row of the first unit, not [0, 1] of the second


def test_a_disagreeing_pair_asks_for_one_more_tap(analysis):
    # The first pair agrees. The second pair disagrees, and its point has two more taps: one right, one wrong.
    probabilities = [
        [0.9, 0.1], [0.8, 0.2],  # pair a: class 0, right
        [0.9, 0.1], [0.3, 0.7],  # pair b: the taps disagree
        [0.95, 0.05],  # the third tap that is right
        [0.1, 0.9],  # the third tap that is wrong
    ]  # fmt: skip
    points = ["a", "a", "b", "b", "b", "b"]
    unit = make_unit(analysis, points, [0, 0, 0, 0, 0, 0], probabilities, pairs=[0, 0, 2, 2, -1, -1])
    items = analysis.collect_items([unit])
    metrics = analysis.disagreement_metrics(items, "mean")
    assert metrics["pairs"] == 2 and metrics["disagree_share"] == 0.5
    assert metrics["expected_taps"] == pytest.approx(2.5)
    # The pair b in two taps: mean [0.6, 0.4] is right. With the right third tap: right. With the wrong one: 0.9+0.3+0.1 vs 0.1+0.7+0.9 is wrong.
    assert metrics["accuracy_third_best_fusion"] == pytest.approx((1 + 0.5) / 2)
    assert metrics["accuracy_third_majority"] == pytest.approx((1 + 0.5) / 2)
    assert metrics["accuracy_agree"] == 1.0 and metrics["no_third_tap"] == 0


# --------------------------------------------------------------------------- the temperature


def test_the_temperature_of_an_overconfident_model_is_above_one(analysis):
    generator = np.random.default_rng(0)
    truth = generator.integers(0, 3, 600)
    guess = np.where(generator.random(600) < 0.6, truth, (truth + 1) % 3)
    probabilities = np.full((600, 3), 0.005)
    probabilities[np.arange(600), guess] = 0.99
    assert analysis.fit_temperature(probabilities, truth) > 1.5
    perfect = np.full((600, 3), 0.005)
    perfect[np.arange(600), truth] = 0.99
    assert analysis.fit_temperature(perfect, truth) < 1.5


def test_the_temperature_of_a_fold_never_sees_the_labels_of_that_fold(analysis):
    generator = np.random.default_rng(1)

    def units(own_labels):
        built = []
        for fold in range(3):
            truth = generator.integers(0, 3, 90) if fold else own_labels
            scores = generator.dirichlet(np.ones(3) * 0.3, 90)
            built.append(make_unit(analysis, [f"p{i}" for i in range(90)], truth, scores, fold=fold))
        return built

    own = generator.integers(0, 3, 90)
    state = generator.bit_generator.state
    first = analysis.fold_temperatures(units(own))
    generator.bit_generator.state = state
    second = analysis.fold_temperatures(units((own + 1) % 3))  # the same scores, other labels in the fold 0
    assert first[0, 0] == second[0, 0]  # the fold 0 does not depend on its own labels
    assert first[0, 1] != second[0, 1] and first[0, 2] != second[0, 2]  # the other folds learn from them


def test_a_held_out_unit_never_trains_the_temperature_of_a_fold(analysis):
    generator = np.random.default_rng(3)
    scores = generator.dirichlet(np.ones(3), 60)
    folds = [
        make_unit(analysis, [f"p{i}" for i in range(60)], generator.integers(0, 3, 60), scores, fold=f) for f in (0, 1)
    ]
    held_out = make_unit(analysis, [f"p{i}" for i in range(60)], generator.integers(0, 3, 60), scores, fold=None)
    held_out.test_session = "s2"
    assert held_out.label.endswith("(test session s2)") and folds[0].label == folds[0].configuration
    alone = analysis.fold_temperatures(folds)
    assert analysis.fold_temperatures([*folds, held_out])[0, 0] == alone[0, 0]
    # The analysis keeps the held-out unit in a configuration of its own.
    table, _ = analysis.analyse([*folds, held_out])
    assert table.empty  # no pairs in these units: both labels group apart without a crash


def test_the_unit_key_gives_the_held_out_session_or_condition(analysis):
    configuration = S.Configuration(("A", "B"), "both", True, (4, 2), "rf")
    for kind, name in (("session", "20261201_table1_s1"), ("condition", "screwdriver handle")):
        unit = S.Unit(configuration, 0, None, **{f"test_{kind}": name})
        expected = (name, "") if kind == "session" else ("", name)
        assert analysis.holdout_of_unit(unit.key) == expected
    assert analysis.holdout_of_unit(S.Unit(configuration, 0, 2).key) == ("", "")


def test_a_held_out_unit_has_no_temperature(analysis):
    unit = make_unit(analysis, ["p1", "p2"], [0, 1], np.eye(2), fold=None)
    assert np.isnan(analysis.fold_temperatures([unit])[0, None])
    lone = make_unit(analysis, ["p1", "p2"], [0, 1], np.eye(2), fold=0)
    assert np.isnan(analysis.fold_temperatures([lone])[0, 0])


# --------------------------------------------------------------------------- the report


def test_coverage_keeps_equal_scores_together(analysis):
    confidence = np.array([1.0, 1.0, 1.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    correct = np.array([1, 1, 1, 1, 1, 1, 0, 1, 0, 0], dtype=bool)
    table = analysis.coverage_table(confidence, correct)
    assert table[1.0] == (0.7, 1.0)
    assert table[0.8] == pytest.approx((7 / 8, 0.8))
    coverage, accuracy = analysis.curve_points(confidence, correct)
    assert coverage[0] == 0.4 and accuracy[0] == 1.0 and coverage[-1] == 1.0


def test_results_with_different_tap_selections_are_not_merged(analysis, dataset, tmp_path, capsys):
    unit = knn_units(dataset, SCORED_PLAN)[0]
    result = S.evaluate_unit(dataset, unit, SCORED_PLAN)
    for name, conditions in (("first", ["knuckle"]), ("second", ["finger"])):
        S.write_result(
            unit.path(tmp_path / name), {**result, "dataset": {**result["dataset"], "conditions": conditions}}
        )
    assert analysis.main([str(tmp_path / "first"), str(tmp_path / "second")]) == 2
    assert "tap selection mismatch" in capsys.readouterr().err
    assert analysis.main([str(tmp_path / "first")]) == 0


def test_the_analysis_writes_the_report_and_the_figure(analysis, dataset, tmp_path, capsys):
    S.run(dataset, knn_units(dataset, SCORED_PLAN), SCORED_PLAN, tmp_path / "results", log=lambda _: None)
    assert analysis.main([str(tmp_path / "results"), "--output", str(tmp_path / "report")]) == 0
    report = (tmp_path / "report" / "report.md").read_text()
    for heading in ("Fusion of the two taps", "Rejection when the two taps disagree", "Rejection on low confidence"):
        assert heading in report
    assert "| knn | best: A-microphone-notime-4x2-knn |" in report
    assert (tmp_path / "report" / "accuracy_coverage.png").stat().st_size > 1000
    assert (tmp_path / "report" / "configurations.csv").exists()
    assert not re.search("[\u2014\u2013]", report)
    # A folder without scores is an error.
    S.run(dataset, knn_units(dataset, PLAN)[:1], PLAN, tmp_path / "plain", log=lambda _: None)
    assert analysis.main([str(tmp_path / "plain")]) == 2
    assert "--save-scores" in capsys.readouterr().err
