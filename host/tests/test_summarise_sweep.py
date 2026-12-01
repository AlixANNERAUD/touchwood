"""The merge of the result files of the sweep."""

import importlib.util
from pathlib import Path

import pytest
from sweep_data import make_dataset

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
    configurations = S.build_configurations(dataset, [(4, 2)], ["knn"], quick=True)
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
