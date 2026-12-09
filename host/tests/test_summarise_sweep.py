"""The merge of the result files of the sweep."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from sweep_data import configurations_of, make_dataset

from touchwood import sweep as S

PLAN = S.Plan(outer_folds=3, inner_folds=2, seeds=(0, 1), quick=True)
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarise_sweep.py"


@pytest.fixture(scope="module")
def summarise():
    specification = importlib.util.spec_from_file_location("summarise_sweep", SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_the_tables_merge_the_result_files(summarise, tmp_path):
    dataset = make_dataset(boards=("A", "B", "C"))
    configurations = configurations_of(dataset, [(4, 2)], ["knn"], quick=True)
    units = S.build_units(configurations, PLAN, dataset)
    half = len(units) // 2
    S.run(dataset, units[:half], PLAN, tmp_path / "node0", log=lambda _: None)
    S.run(dataset, units[half:], PLAN, tmp_path / "node1", log=lambda _: None)
    summarise.main([str(tmp_path / "node0"), str(tmp_path / "node1"), "--output", str(tmp_path / "summary")])
    frame = summarise.read_units([tmp_path / "node0", tmp_path / "node1"])
    assert len(frame) == len(units)
    table = summarise.per_configuration(frame)
    assert len(table) == len(configurations)
    assert table["complete"].all() and (table["units"] == 6).all()
    assert table["accuracy_mean"].is_monotonic_decreasing
    text = (tmp_path / "summary" / "summary.md").read_text()
    for heading in ("Number of boards", "Sensors", "Time differences between the boards", "paired"):
        assert heading in text
    assert (tmp_path / "summary" / "units.csv").exists()
    assert (tmp_path / "summary" / "configurations.csv").exists()


def fake_result(
    zones="4x2", model="knn", sensors="both", boards=("A", "B"), time=False, seed=0, fold=0, accuracy=0.5, folds=2
):
    name = f"{''.join(boards)}-{sensors}-{'time' if time else 'notime'}-{zones}-{model}"
    return {
        "unit": f"{name}/seed{seed}-fold{fold}",
        "configuration": {
            "boards": list(boards),
            "sensors": sensors,
            "time_differences": time,
            "zones": zones,
            "model": model,
        },
        "seed": seed,
        "fold": fold,
        "outer_folds": folds,
        "accuracy": accuracy,
        "balanced_accuracy": accuracy,
        "n_test": 10,
        "chosen_parameters": {},
        "seconds": 1.0,
        "confusion_matrix": [[1]],
    }


def write_fake(folder, result):
    path = folder / f"{result['unit']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


@pytest.mark.parametrize(
    "selection",
    [
        {"conditions": ["knuckle"]},
        {"condition_aliases": {"finger": "knuckle"}},
        {"min_confidence": "high"},
        {"train_extra_conditions": ["handle"]},
    ],
)
def test_summary_rejects_mixed_selections_before_deduplication(summarise, tmp_path, selection):
    legacy = fake_result(folds=1)
    write_fake(tmp_path / "legacy", legacy)
    write_fake(tmp_path / "filtered", dict(legacy, dataset=selection))
    with pytest.raises(SystemExit, match="tap selection mismatch"):
        summarise.read_units([tmp_path / "legacy", tmp_path / "filtered"])
    write_fake(tmp_path / "legacy", dict(fake_result(model="logreg"), dataset=selection))
    with pytest.raises(SystemExit, match="tap selection mismatch"):
        summarise.read_units([tmp_path / "legacy"])


def test_summary_accepts_legacy_and_explicit_default_selection(summarise, tmp_path):
    write_fake(tmp_path, fake_result(fold=0))
    defaults = {"conditions": None, "condition_aliases": {}, "min_confidence": "low"}
    write_fake(tmp_path, dict(fake_result(fold=1), dataset=defaults))
    assert len(summarise.read_units([tmp_path])) == 2


@pytest.mark.parametrize("quick", [False, True])
def test_summary_checks_the_grid_of_cnn_results_before_deduplication(summarise, tmp_path, quick):
    legacy = dict(fake_result(model="cnn"), quick=quick)
    default_grid = S.Plan(quick=quick).cnn_grid
    custom_grid = {"width": [1.5, 2.0], "learning_rate": [0.003]}
    first, second = tmp_path / "first", tmp_path / "second"
    write_fake(first, legacy)
    write_fake(second, dict(fake_result(model="knn"), cnn_grid=custom_grid))
    write_fake(second, dict(legacy, cnn_grid=default_grid))
    assert len(summarise.read_units([first, second])) == 2
    write_fake(second, dict(legacy, cnn_grid=custom_grid))
    with pytest.raises(SystemExit, match="CNN grid mismatch"):
        summarise.read_units([first, second])


def test_summary_checks_the_backend_of_cnn_results_before_deduplication(summarise, tmp_path):
    legacy = fake_result(model="cnn")
    first, second = tmp_path / "first", tmp_path / "second"
    write_fake(first, legacy)
    write_fake(first, dict(fake_result(model="knn"), cnn_backend="torch"))
    write_fake(second, dict(legacy, cnn_backend="keras"))
    units = summarise.read_units([first, second])
    assert units.loc[units["model"] == "cnn", "cnn_backend"].tolist() == ["keras"]
    write_fake(second, dict(legacy, cnn_backend="torch"))
    with pytest.raises(SystemExit, match="CNN backend mismatch"):
        summarise.read_units([first, second])
    write_fake(first, dict(fake_result(model="cnn", fold=1), cnn_backend="torch"))
    with pytest.raises(SystemExit, match="CNN backend mismatch"):
        summarise.read_units([first])


def test_the_learning_curve_uses_distinct_colours_for_more_than_ten_models():
    path = SCRIPT.with_name("plot_learning_curve.py")
    specification = importlib.util.spec_from_file_location("plot_learning_curve", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    models = [*S.MODELS, "another_model"]
    curve = pd.DataFrame({"model": models, "zones": "4x2", "n_train_mean": 50, "best": 0.6})
    figure = module.plot(curve, "best", None)
    try:
        lines = figure.axes[0].lines[: len(models)]
        assert len({line.get_color() for line in lines}) == len(models)
    finally:
        module.plt.close(figure)


def test_summary_pairs_hybrid_augmentation_with_the_hybrid_baseline(summarise, tmp_path):
    for model, accuracy in (("cnn_hybrid", 0.6), ("cnn_hybrid_aug", 0.8), ("cnn_hybrid_points", 0.9)):
        write_fake(tmp_path, fake_result(model=model, folds=1, accuracy=accuracy))
    units = summarise.read_units([tmp_path])
    configurations = summarise.per_configuration(units)
    paired = summarise.augmentation_pairs(configurations, "cnn_hybrid", "cnn_hybrid_aug")
    assert paired.at["4x2", "pairs"] == 1
    assert paired.at["4x2", "mean_difference"] == 0.2
    assert "## Hybrid CNN augmentation, paired" in summarise.render(units, configurations)


def test_board_count_comparison_includes_four_boards(summarise, tmp_path):
    write_fake(tmp_path, fake_result(boards=tuple("ABCD"), folds=1))
    units = summarise.read_units([tmp_path])
    summary = summarise.render(units, summarise.per_configuration(units))
    comparison = summary.split("## Number of boards\n", 1)[1].split("\n## ", 1)[0]
    assert "| best 4 | mean 4 |" in comparison


def test_only_complete_configurations_are_ranked_and_a_single_unit_has_no_spread(summarise, tmp_path):
    for fold in range(2):  # complete: 2 folds x 1 seed
        within = fake_result(fold=fold, accuracy=0.6)
        within.update(train_sessions=["first", "second"] if fold else ["first"], test_sessions=["second"])
        write_fake(tmp_path, within)
        write_fake(tmp_path, fake_result(time=True, fold=fold, accuracy=0.7))
    write_fake(tmp_path, fake_result(sensors="microphone", fold=0, accuracy=0.99))  # incomplete: 1 of 2 folds
    write_fake(tmp_path, fake_result(model="rf", folds=1, accuracy=0.4))  # complete with one unit: no spread
    (tmp_path / "knn").mkdir(exist_ok=True)
    (tmp_path / "knn" / "broken.json").write_text('{"accuracy": 0.')
    units = summarise.read_units([tmp_path])
    assert units.attrs["ignored"] == 1
    table = summarise.per_configuration(units)
    assert len(table[(table["model"] == "knn") & (table["accuracy_mean"] == 0.6)]) == 1
    incomplete = table[~table["complete"]]
    assert list(incomplete["sensors"]) == ["microphone"]
    single = table[table["model"] == "rf"].iloc[0]
    assert single["complete"] and single["accuracy_std"] != single["accuracy_std"]  # NaN
    text = summarise.render(units, table)
    assert "0.990" not in text  # the incomplete configuration appears in no ranking and no comparison
    assert "incomplete configurations: 1" in text and "1 result file(s)" in text
    assert "16x8" not in text


def test_every_table_with_the_grid_16x8_carries_the_caveat(summarise, tmp_path):
    for zones in ("4x2", "16x8"):
        for time in (False, True):
            write_fake(tmp_path, fake_result(zones=zones, time=time, folds=1, accuracy=0.8))
    units = summarise.read_units([tmp_path])
    text = summarise.render(units, summarise.per_configuration(units))
    caveat = summarise.SEEN_SQUARE_CAVEAT
    assert "already seen square" in caveat
    # once at the top, then after the table of the grid 16x8 and after each comparison that has a row for it
    assert text.count(caveat) >= 1 + 1 + 3 + 1


def test_cross_session_table_matches_configurations_and_keeps_directions_separate(summarise, tmp_path):
    for boards, accuracy in [(("A",), 0.6), (("B",), 0.8), (("C",), 0.99)]:
        write_fake(tmp_path, fake_result(boards=boards, folds=1, accuracy=accuracy))

    def write_cross(train_session, test_session, boards, accuracy, zones="4x2", seeds=1):
        result = fake_result(boards=boards, zones=zones, accuracy=accuracy, fold=None, folds=0)
        name, _ = result["unit"].split("/")
        result.update(
            unit=f"{name}/seed0-test-session-{test_session}",
            train_sessions=[train_session],
            test_session=test_session,
            requested_seeds=seeds,
        )
        write_fake(tmp_path, result)

    write_cross("first", "second", ("A",), 0.3)
    write_cross("first", "second", ("B",), 0.5)
    write_cross("first", "second", ("A", "B"), 0.9)
    write_cross("second", "first", ("A",), 0.4)
    write_cross("first", "second", ("A",), 0.2, zones="16x8")
    write_cross("first", "second", ("B",), 0.98, zones="16x8", seeds=2)
    units = summarise.read_units([tmp_path])
    configurations = summarise.per_configuration(units)
    table = summarise.held_out_table(configurations, "session").set_index(["test_session", "zones"])
    row = table.loc[("second", "4x2")]
    assert row["train_sessions"] == "first"
    assert (row["configurations"], row["cross_best"], row["cross_mean"]) == pytest.approx((3, 0.9, 1.7 / 3))
    assert (row["matched"], row["matched_cross_best"], row["matched_cross_mean"]) == pytest.approx((2, 0.5, 0.4))
    assert (row["within_best"], row["within_mean"]) == pytest.approx((0.8, 0.7))
    assert table.loc[("first", "4x2"), "cross_best"] == 0.4
    finest = table.loc[("second", "16x8")]
    assert (finest["configurations"], finest["cross_best"], finest["matched"]) == (1, 0.2, 0)
    assert pd.isna(finest["within_best"])

    before, after = summarise.render(units, configurations).split("## Cross-session evaluation")
    assert "0.990" in before and "0.900" not in before
    assert "0.900" in after and "0.990" not in after
    assert summarise.SEEN_SQUARE_CAVEAT not in before + after
    cross = units[units["test_session"] != ""]
    cross_only = summarise.render(cross, summarise.per_configuration(cross))
    assert "## Cross-session evaluation" in cross_only and "## Number of boards" not in cross_only


def test_held_out_condition_summary_reports_single_tap_accuracy_and_matches_outer_folds(summarise, tmp_path):
    def write_condition(condition, boards, accuracy, *, zones="4x2", seeds=1):
        result = fake_result(boards=boards, zones=zones, accuracy=accuracy, fold=None, folds=0)
        name, _ = result["unit"].split("/")
        result.update(unit=f"{name}/seed0-test-condition-{condition}", test_condition=condition, requested_seeds=seeds)
        write_fake(tmp_path, result)

    write_fake(tmp_path, fake_result(boards=("A",), folds=1, accuracy=0.8))
    write_fake(tmp_path, fake_result(boards=("A",), folds=1, accuracy=0.6, zones="16x8"))
    write_condition("knuckle", ("A",), 0.3)
    write_condition("knuckle", ("B",), 0.4)
    write_condition("knuckle", ("C",), 0.99, seeds=2)
    write_condition("finger", ("A",), 0.5)
    write_condition("finger", ("A",), 0.2, zones="16x8")

    units = summarise.read_units([tmp_path])
    configurations = summarise.per_configuration(units)
    table = summarise.held_out_table(configurations, "condition").set_index(["test_condition", "zones"])
    row = table.loc[("knuckle", "4x2")]
    assert (row["configurations"], row["cross_best"], row["cross_mean"]) == pytest.approx((2, 0.4, 0.35))
    assert (row["matched"], row["matched_cross_mean"], row["within_mean"]) == pytest.approx((1, 0.3, 0.8))
    assert table.loc[("finger", "4x2"), "cross_best"] == 0.5

    summary = summarise.render(units, configurations)
    assert "units: 7, configurations: 7" in summary and "incomplete configurations: 1" in summary
    _, section = summary.split("## Held-out condition evaluation")
    assert "0.350" in section and "0.800" in section and "0.990" not in section
    assert "outer-fold baseline for 16x8 uses the twin-tap split" in section
    assert summarise.SEEN_SQUARE_CAVEAT in summary

    held_out = units[units["test_condition"] != ""]
    condition_only = summarise.render(held_out, summarise.per_configuration(held_out))
    assert "units: 5, configurations: 5" in condition_only and "incomplete configurations: 1" in condition_only
    assert "## Held-out condition evaluation" in condition_only and "0.350" in condition_only
    assert "## Single taps and double taps" not in condition_only and "## Number of boards" not in condition_only


def test_double_tap_summary_keeps_test_conditions_separate_and_weights_by_pair_count(summarise, tmp_path):
    write_fake(tmp_path, fake_result(folds=1, accuracy=0.8))
    for seed, pairs, single, double in [(0, 1, 0.5, 1.0), (1, 3, 0.0, 0.0)]:
        held_out = fake_result(seed=seed, fold=None, folds=0, accuracy=0.2)
        name, _ = held_out["unit"].split("/")
        held_out.update(
            unit=f"{name}/seed{seed}-test-condition-knuckle",
            test_condition="knuckle",
            n_double_tap_pairs=pairs,
            single_tap_accuracy_on_pairs=single,
            double_tap_accuracy=double,
        )
        write_fake(tmp_path, held_out)
    units = summarise.read_units([tmp_path])
    configurations = summarise.per_configuration(units)
    assert len(configurations) == 2 and configurations["complete"].all()
    condition = configurations.loc[configurations["test_condition"] == "knuckle"].iloc[0]
    assert condition["scored_pairs"] == 4
    assert condition["single_tap_accuracy_on_pairs"] == 0.125
    assert condition["double_tap_accuracy"] == 0.25
    summary = summarise.render(units, configurations)
    comparison = summary.split("## Single taps and double taps")[1]
    assert "knuckle | 1 | 4 | 0.125 | 0.250" in comparison
    assert "0.800" not in comparison
    held_out = units[units["test_condition"] != ""]
    condition_only = summarise.render(held_out, summarise.per_configuration(held_out))
    assert "## Single taps and double taps" in condition_only and "## Number of boards" not in condition_only


def write_fraction(folder, fraction, accuracy, n_train, folds=2, done=2, **options):
    for fold in range(done):
        result = fake_result(fold=fold, accuracy=accuracy, folds=folds, **options)
        if fraction < 1.0:
            name, tail = result["unit"].split("/")
            result["unit"] = f"{name}-fraction{fraction:g}/{tail}"
            result["configuration"]["train_fraction"] = fraction
            result["train_fraction"] = fraction
        result["n_train"] = n_train + fold
        write_fake(folder, result)


def test_the_learning_curve_compares_the_same_configurations_at_every_fraction(summarise, tmp_path):
    write_fraction(tmp_path, 1.0, 0.8, 200)  # a result without the key `train_fraction`: fraction 1
    write_fraction(tmp_path, 0.25, 0.3, 50)
    write_fraction(tmp_path, 1.0, 0.6, 200, sensors="imu")
    write_fraction(tmp_path, 0.25, 0.5, 52, sensors="imu")
    write_fraction(tmp_path, 1.0, 0.99, 200, sensors="microphone")  # no result at 0.25
    write_fraction(tmp_path, 1.0, 0.1, 200, time=True)
    write_fraction(tmp_path, 0.25, 0.95, 50, time=True, done=1)  # incomplete at 0.25
    write_fraction(tmp_path, 1.0, 0.7, 200, model="rf")  # a model without a reduced fraction
    write_fraction(tmp_path, 1.0, 0.7, 128, zones="16x8")
    units = summarise.read_units([tmp_path])
    curve = summarise.learning_curve(units, summarise.per_configuration(units))
    assert list(curve["model"]) == ["knn", "knn"] and list(curve["zones"]) == ["4x2", "4x2"]
    assert list(curve["train_fraction"]) == [0.25, 1.0]
    assert list(curve["configurations"]) == [2, 2]
    assert list(curve["best"]) == pytest.approx([0.5, 0.8])
    assert list(curve["mean"]) == pytest.approx([0.4, 0.7])
    assert list(curve["n_train_mean"]) == pytest.approx([51.5, 200.5])


def test_the_rankings_use_the_training_fraction_one_only(summarise, tmp_path):
    write_fraction(tmp_path, 1.0, 0.6, 200)
    write_fraction(tmp_path, 0.25, 0.987, 50)
    units = summarise.read_units([tmp_path])
    text = summarise.render(units, summarise.per_configuration(units))
    ranking, curve = text.split("## Learning curve")
    assert "0.987" not in ranking and "0.987" in curve and "0.600" in ranking
    assert "1 configurations have a training fraction below 1" in ranking
    assert "incomplete configurations: 0" in ranking


def test_a_summary_without_a_reduced_fraction_has_no_learning_curve(summarise, tmp_path):
    write_fraction(tmp_path, 1.0, 0.6, 200)
    units = summarise.read_units([tmp_path])
    assert "No learning-curve result." in summarise.render(units, summarise.per_configuration(units))


def test_a_summary_of_reduced_fractions_only_still_renders(summarise, tmp_path):
    write_fraction(tmp_path, 0.25, 0.4, 50)
    units = summarise.read_units([tmp_path])
    text = summarise.render(units, summarise.per_configuration(units))
    assert "| 4x2 | knn | 0.250 |" in text


def test_the_merge_writes_the_learning_curve_and_the_plot_draws_it(summarise, tmp_path):
    write_fraction(tmp_path / "results", 1.0, 0.8, 200)
    write_fraction(tmp_path / "results", 0.25, 0.3, 50)
    summarise.main([str(tmp_path / "results"), "--output", str(tmp_path / "summary")])
    curve = tmp_path / "summary" / "learning_curve.csv"
    table = pd.read_csv(curve)
    assert list(table["train_fraction"]) == [0.25, 1.0]
    assert list(table["best"]) == pytest.approx([0.3, 0.8])
    assert list(table["n_train_mean"]) == pytest.approx([50.5, 200.5])
    specification = importlib.util.spec_from_file_location(
        "plot_learning_curve", SCRIPT.with_name("plot_learning_curve.py")
    )
    plot = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(plot)
    plot.main([str(curve), "--output", str(tmp_path / "figure.svg"), "--statistic", "mean"])
    assert (tmp_path / "figure.svg").read_text().lstrip().startswith("<?xml")


def test_a_merge_without_a_reduced_fraction_removes_an_old_learning_curve(summarise, tmp_path):
    write_fraction(tmp_path / "results", 1.0, 0.8, 200)
    (tmp_path / "results" / "learning_curve.csv").write_text("old")
    summarise.main([str(tmp_path / "results")])
    assert not (tmp_path / "results" / "learning_curve.csv").exists()
