"""The merge of the result files of the sweep."""

import importlib.util
import json
from pathlib import Path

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


def test_only_complete_configurations_are_ranked_and_a_single_unit_has_no_spread(summarise, tmp_path):
    for fold in range(2):  # complete: 2 folds x 1 seed
        write_fake(tmp_path, fake_result(fold=fold, accuracy=0.6))
        write_fake(tmp_path, fake_result(time=True, fold=fold, accuracy=0.7))
    write_fake(tmp_path, fake_result(sensors="microphone", fold=0, accuracy=0.99))  # incomplete: 1 of 2 folds
    write_fake(tmp_path, fake_result(model="rf", folds=1, accuracy=0.4))  # complete with one unit: no spread
    (tmp_path / "knn").mkdir(exist_ok=True)
    (tmp_path / "knn" / "broken.json").write_text('{"accuracy": 0.')
    units = summarise.read_units([tmp_path])
    assert units.attrs["ignored"] == 1
    table = summarise.per_configuration(units)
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
