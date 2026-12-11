"""The per-tap normalisation of the time differences of arrival."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sweep_data import configurations_of, make_dataset, margined

from touchwood import sweep as S
from touchwood.features import TIME_DIFFERENCE_NORMALISATIONS, normalise_per_tap, time_differences, time_inputs

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
BOARDS = ("A", "B", "C")


def load_script(name):
    specification = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def configuration_data(dataset, normalisation, model="rf", boards=BOARDS):
    configuration = S.Configuration(boards, "microphone", True, (4, 2), model, 1.0, normalisation)
    return dataset.for_configuration(configuration)


@pytest.fixture(scope="module")
def dataset():
    return make_dataset(boards=BOARDS, missing_time=0.05)


def test_each_tap_has_mean_0_and_standard_deviation_1():
    differences = np.random.default_rng(0).normal(size=(50, 3))
    normalised = normalise_per_tap(differences)
    assert normalised.shape == (50, 4)  # one column for each board
    assert np.allclose(normalised.mean(axis=1), 0.0, atol=1e-12)
    assert np.allclose(normalised.std(axis=1), 1.0)


def test_three_boards_keep_more_than_the_order_of_the_differences():
    first, second = normalise_per_tap(np.array([[1.0, 2.0], [0.1, 2.0]]))
    assert not np.allclose(first, second)


def test_the_choice_of_the_first_board_does_not_change_the_values():
    times = np.random.default_rng(1).normal(size=(20, 3))
    forward = {board: times[:, i] for i, board in enumerate(BOARDS)}
    from_a = normalise_per_tap(time_differences(forward, ("A", "B", "C")))
    from_c = normalise_per_tap(time_differences(forward, ("C", "A", "B")))
    assert np.allclose(from_a[:, [2, 0, 1]], from_c)


def test_equal_arrival_times_give_zero_and_a_missing_time_gives_a_missing_row():
    normalised = normalise_per_tap(np.array([[0.0, 0.0], [1.0, np.nan]]))
    assert np.array_equal(normalised[0], np.zeros(3))
    assert np.isnan(normalised[1]).all()


def test_a_common_factor_on_the_differences_of_a_tap_changes_nothing(dataset):
    factor = np.random.default_rng(2).uniform(0.5, 2.0, dataset.taps)
    raw = dict(dataset.raw)
    for board in BOARDS[1:]:
        raw[f"t_{board}"] = raw["t_A"] + factor * (raw[f"t_{board}"] - raw["t_A"])
    scaled = S.Dataset(raw, dataset.labels)
    reference = configuration_data(dataset, "per-tap").matrix
    assert np.allclose(configuration_data(scaled, "per-tap").matrix, reference, equal_nan=True)
    raw_reference = configuration_data(dataset, "none").matrix
    assert not np.allclose(configuration_data(scaled, "none").matrix, raw_reference, equal_nan=True)


def test_none_gives_the_features_without_the_option_bit_for_bit(dataset):
    configuration = S.Configuration(BOARDS, "microphone", True, (4, 2), "rf")
    data = dataset.for_configuration(configuration)
    differences = time_differences(dataset.times, BOARDS)
    expected = np.hstack([*S.handcrafted_blocks(configuration, dataset.audio, dataset.imu), differences])
    assert np.array_equal(data.matrix, expected, equal_nan=True)
    assert np.array_equal(data.time, differences, equal_nan=True)
    assert configuration.key == "ABC-microphone-time-4x2-rf"


@pytest.mark.parametrize("normalisation", TIME_DIFFERENCE_NORMALISATIONS)
def test_the_handcrafted_features_and_the_cnn_input_use_the_same_time_columns(dataset, normalisation):
    data = configuration_data(dataset, normalisation, model="cnn")
    expected = time_inputs(time_differences(dataset.times, BOARDS), normalisation)
    columns = {"none": 2, "per-tap": 3, "both": 5}[normalisation]
    assert expected.shape == (dataset.taps, columns)
    assert np.array_equal(data.matrix[:, -columns:], expected, equal_nan=True)
    assert data.matrix.shape[1] == data.handcrafted.shape[1] + columns
    train = np.arange(0, dataset.taps, 2)
    inputs = S.cnn_inputs(data, train)["time"]
    assert inputs.shape == expected.shape and np.isfinite(inputs).all()
    finite = np.isfinite(expected[train]).all(axis=1)
    assert np.allclose(inputs[train][finite].mean(axis=0), 0.0, atol=0.2)


class LastNormalDraw:
    """A generator that keeps the state from before the last call of `normal`."""

    def __init__(self, seed):
        self.generator = np.random.default_rng(seed)
        self.state = None

    def __getattr__(self, name):
        return getattr(self.generator, name)

    def normal(self, *arguments):
        self.state = self.generator.bit_generator.state
        return self.generator.normal(*arguments)


def test_the_augmentation_without_normalisation_jitters_the_scaled_differences():
    dataset = margined(make_dataset(boards=BOARDS, missing_time=0.05))
    data = configuration_data(dataset, "none", model="cnn_aug")
    train = np.arange(0, dataset.taps, 2)
    rows = train[:16]
    rng = LastNormalDraw(0)
    batch = S.augment_cnn_inputs(data, train, rows, rng)["time"]
    # The expression of the sweep before the option, with the same random draw.
    differences = time_differences(dataset.times, BOARDS)
    mean = np.nanmean(differences[train], axis=0)
    std = np.nanstd(differences[train], axis=0)
    scaled = np.nan_to_num((differences - mean) / std).astype(np.float32)
    replay = np.random.default_rng()
    replay.bit_generator.state = rng.state
    jitter = replay.normal(0.0, S.AUGMENT_TIME_JITTER_MS, (len(rows), scaled.shape[1])) / std
    assert np.array_equal(batch, (scaled[rows] + jitter).astype(np.float32))


@pytest.mark.parametrize("normalisation", ["per-tap", "both"])
def test_the_augmentation_jitters_the_differences_before_the_normalisation(normalisation, monkeypatch):
    dataset = margined(make_dataset(boards=BOARDS))
    data = configuration_data(dataset, normalisation, model="cnn_aug")
    train = rows = np.arange(dataset.taps)
    clean = S.cnn_inputs(data, train)["time"]
    monkeypatch.setattr(S, "AUGMENT_TIME_JITTER_MS", 0.0)
    batch = S.augment_cnn_inputs(data, train, rows, np.random.default_rng(0))["time"]
    assert np.allclose(batch, clean, atol=1e-6)
    monkeypatch.setattr(S, "AUGMENT_TIME_JITTER_MS", 0.5)
    batch = S.augment_cnn_inputs(data, train, rows, np.random.default_rng(0))["time"]
    assert batch.shape == clean.shape and not np.allclose(batch, clean)
    # Without the column scaling, each row of the per-tap columns is still normalised. A jitter after the
    # normalisation would break this.
    std = S.scaled_time(data, train)[1]
    columns = batch * std + data.time[train].mean(axis=0)
    per_tap = columns[:, -len(BOARDS) :]
    assert np.allclose(per_tap.mean(axis=1), 0.0, atol=1e-5)
    assert np.allclose(per_tap.std(axis=1), 1.0, atol=1e-5)


def test_only_the_configurations_with_time_differences_take_the_normalisation(dataset):
    configurations = configurations_of(dataset, [(4, 2)], ["knn"], quick=True, time_difference_normalisation="per-tap")
    with_time = [c for c in configurations if c.time_differences]
    assert with_time and all(c.time_difference_normalisation == "per-tap" for c in with_time)
    assert all("-time_per_tap-" in c.key and len(c.key.split("-")) == 5 for c in with_time)
    assert all(c.time_difference_normalisation == "none" for c in configurations if not c.time_differences)


def test_the_command_line_accepts_the_normalisation():
    sweep = load_script("sweep")
    assert sweep.parse_arguments([]).time_difference_normalisation == "none"
    arguments = sweep.parse_arguments(["--time-difference-normalisation", "both"])
    assert arguments.time_difference_normalisation == "both"


def test_the_summary_compares_each_normalisation_with_the_raw_differences(tmp_path):
    summarise = load_script("summarise_sweep")
    dataset = make_dataset(boards=BOARDS)
    plan = S.Plan(outer_folds=3, inner_folds=2, seeds=(0,), quick=True)
    for normalisation in TIME_DIFFERENCE_NORMALISATIONS:
        configurations = configurations_of(
            dataset,
            [(4, 2)],
            ["knn"],
            board_subsets=(BOARDS,),
            sensors=("microphone",),
            time_difference_normalisation=normalisation,
        )
        S.run(dataset, S.build_units(configurations, plan, dataset), plan, tmp_path, log=lambda _: None)
    summarise.main([str(tmp_path)])
    table = summarise.per_configuration(summarise.read_units([tmp_path]))
    pairs = summarise.normalisation_pairs(table)
    assert list(pairs["time_difference_normalisation"]) == ["both", "per-tap"]
    assert (pairs["pairs"] == 1).all()
    assert len(summarise.time_pairs(table)) == 3  # each normalisation against the run without time differences
    assert "Time-difference normalisation, paired" in (tmp_path / "summary.md").read_text()
    factors = summarise.factor_table(table, "time_differences")
    labels = factors.index.get_level_values("time_difference_normalisation")
    assert sorted(labels) == ["-", "both", "none", "per-tap"]
    assert np.isnan(factors.loc[("4x2", "knn", "-"), ("mean", "with")])  # no time differences, so no "with"
