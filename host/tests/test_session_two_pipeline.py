"""Record, label and load two sessions on three simulated boards."""

import csv
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from simulation import board_arrays, write_take

from touchwood.dataset import IMU_PRE, load_recordings
from touchwood.recording import Take
from touchwood.sweep import Configuration, Dataset, load_raw, make_folds

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
OLD_SESSION = "20261201_table1_s1"
NEW_SESSION = "20261208_table1_s2"
POSITIONS = {"A": (30, 70), "B": (140, 60), "C": (50, 10)}
BOARDS = tuple(POSITIONS)
COLUMNS, ROWS, PITCH = 4, 2, 40
GRID = [(column, row) for row in range(ROWS) for column in range(COLUMNS)]
CONTINUOUS_LABELS = [f"p{column:02d}_{row:02d}" for column, row in GRID for _ in range(2)]
CENTRES = (np.repeat(GRID, 2, axis=0) + 0.5) * PITCH
CONTINUOUS_SECONDS = np.repeat(np.arange(len(GRID)), 2) + np.tile([0.6, 0.92], len(GRID))
FAST_CONTINUOUS_SECONDS = np.repeat(np.arange(len(GRID)) * 0.82, 2) + np.tile([0.6, 0.88], len(GRID))
PASS_SHIFT_SECONDS = 0.12
GUIDED_SECONDS = np.array([0.6005, 1.0705, 1.6225, 2.0845, 2.8125])


def simulate_take(generator, seconds, delays, *, imu_offset_ms, sync=True, drift=True):
    boards = {}
    blocks = int(np.ceil((seconds[-1] + 0.6) / 0.016))
    for board, start_ms, timer_ppm in zip(delays, (0, 28, 64, 81), (40, -25, 16, -35)):
        arrivals = seconds + delays[board] / 1000
        timer_ppm = timer_ppm if drift else 0
        fields = board_arrays(
            generator,
            start_ms=start_ms,
            timer_ppm=timer_ppm,
            taps=arrivals.tolist(),
            delay_ms=0,
            sync=sync,
            blocks=blocks,
        )
        audio_end_ms = np.arange(1, blocks + 1) * 16 / (1 + timer_ppm * 1e-6)
        fields["audio_timestamp"] = np.rint(audio_end_ms * 1000).astype(np.uint32)
        # Sample the simulated IMU at 1 kHz and change its start time for each take.
        frame_length = 20
        imu_count = int((audio_end_ms[-1] - imu_offset_ms) // frame_length) * frame_length
        imu = generator.integers(-2, 3, size=(imu_count, 6), dtype=np.int16)
        imu_indices = np.rint(arrivals * 1000 - start_ms - imu_offset_ms).astype(int)
        imu[imu_indices, 0] = 1000
        frame_sequence = np.arange(0, imu_count, frame_length, dtype=np.uint32)
        fields.update(
            imu=imu,
            imu_frame_seq=frame_sequence,
            imu_frame_len=np.full_like(frame_sequence, frame_length),
            imu_frame_timestamp=(frame_sequence + frame_length - 1 + imu_offset_ms) * 1000,
            imu_frame_overrun=np.zeros(len(frame_sequence), dtype=bool),
            info="touchwood acquisition v1; imu_fs=1000",
        )
        boards[board] = fields
    return boards


def label_pass(folder, label, monkeypatch, positions=POSITIONS, rows=ROWS, options=()):
    script = SCRIPTS / "label_sequence.py"
    boards = " ".join(f"{name}={x},{y}" for name, (x, y) in positions.items())
    arguments = ["--columns", str(COLUMNS), "--rows", str(rows), "--pitch", str(PITCH), "--boards", boards, *options]
    with monkeypatch.context() as environment:
        environment.setattr(sys, "argv", [str(script), str(folder), label, *arguments])
        runpy.run_path(str(script), run_name="__main__")
    with (folder / f"{label}_labels.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def label_simulated_grid(tmp_path, monkeypatch, missing=(), taps=2, setup=False, options=()):
    positions = {"A": (20, 80), "B": (140, 80), "C": (50, 20), "D": (110, 20)}
    points = [(c, r) for r in range(4) for c in range(COLUMNS) if (c, r) not in missing]
    times = (2.8 if setup else 0.6) + np.arange(len(points)) * 1.4
    seconds = (times[:, None] + np.arange(taps) * 0.22).ravel()
    centres = (np.repeat(points, taps, axis=0) + 0.5) * PITCH
    if setup:
        seconds = np.r_[0.6, seconds]
        centres = np.vstack([[155, 20], centres])
    delays = {board: np.linalg.norm(centres - position, axis=1) * 10 / 440 for board, position in positions.items()}
    fields = simulate_take(np.random.default_rng(42), seconds, delays, imu_offset_ms=50)
    write_take(tmp_path, NEW_SESSION, "continuous", "150001", fields)
    rows = label_pass(tmp_path / NEW_SESSION, "continuous", monkeypatch, positions, rows=4, options=options)
    return rows, [f"p{c:02d}_{r:02d}" for c, r in points for _ in range(taps)]


@pytest.mark.parametrize("missing_row", [0, 1, 3])
def test_missing_row_requires_operator_input(tmp_path, monkeypatch, missing_row):
    missing = [(c, missing_row) for c in range(COLUMNS)]
    with pytest.raises(SystemExit, match="specify absent rows with --missing-row"):
        label_simulated_grid(tmp_path, monkeypatch, missing)
    assert not list(tmp_path.rglob("*_labels.csv"))
    rows, expected = label_simulated_grid(tmp_path, monkeypatch, missing, options=("--missing-row", str(missing_row)))
    assert [row["label"] for row in rows] == expected


def test_merged_rows_are_rejected_even_with_a_named_missing_row():
    shared_rows = runpy.run_path(str(SCRIPTS / "label_sequence.py"))["shared_rows"]
    with pytest.raises(SystemExit, match="invalid row sizes"):
        shared_rows(None, [0, 16, 48, 64], 16, 4, [3])


def test_missing_row_suggestion_requires_a_clear_jump(capsys):
    shared_rows = runpy.run_path(str(SCRIPTS / "label_sequence.py"))["shared_rows"]
    starts = [0, 4, 8, 12, 16, 20]
    with pytest.raises(SystemExit):
        shared_rows(np.repeat([[0], [1], [2], [3], [4]], 4, axis=0), starts, 4, 6, [])
    output = capsys.readouterr().out
    assert "cannot be found" in output and "Suggestion" not in output

    features = np.repeat([[0], [1], [3], [4], [5]], 4, axis=0)
    with pytest.raises(SystemExit):
        shared_rows(features, starts, 4, 6, [])
    assert "Suggestion: check --missing-row 2" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="contradicts"):
        shared_rows(features, starts, 4, 6, [3])
    np.testing.assert_array_equal(shared_rows(features, starts, 4, 6, [2]), [0, 1, 3, 4, 5])


def test_skipped_square_marks_the_whole_row_low(tmp_path, monkeypatch):
    rows, _ = label_simulated_grid(tmp_path, monkeypatch, missing=[(2, 1)])
    affected = [row for row in rows if row["label"].endswith("_01")]
    assert len(affected) == 6
    assert all(row["confidence"] == "low" and "row has 3 detected squares" in row["reason"] for row in affected)
    assert all("row has 3 matched squares" in row["reason"] for row in affected)


def test_order_checks_flag_a_shift_even_with_the_expected_square_count():
    module = runpy.run_path(str(SCRIPTS / "label_sequence.py"))
    columns, rows = 8, 4
    grid = np.array([(column, row) for row in range(rows) for column in range(columns)])
    centres = (grid + 0.5) * 10
    boards = {name: SimpleNamespace(position=np.array(position)) for name, position in POSITIONS.items()}
    model = module["PositionModel"](boards, columns, rows)
    features = np.array([[-0.3 * column, -0.2 * column + 0.08 * row] for column, row in grid])
    features[columns : 2 * columns] += [0.3, 0.2]
    model.fit(centres, features)
    shifted = module["verify_order"](
        model,
        [[None]] * len(grid),
        features,
        np.arange(len(grid)),
        grid,
        centres,
        SimpleNamespace(columns=columns, rows=rows),
        check_shift=True,
    )
    assert 1 in shifted


def test_join_split_pairs_requires_consistent_timing_and_preserves_existing_pairs():
    module = runpy.run_path(str(SCRIPTS / "label_sequence.py"))
    events = [
        module["Event"](time=time, onset_time={"A": time, "B": time + column * 0.0002})
        for column, start in enumerate((0.6, 2.0, 3.4, 4.8, 6.2))
        for time in (start, start + 0.6)
    ]
    squares = [[*events[:2]], *([event] for event in events[2:])]
    expected = [events[i : i + 2] for i in range(0, len(events), 2)]
    assert module["join_split_pairs"](squares, 5, ["A", "B"]) == expected

    events[3].onset_time["B"] += 0.003
    assert module["join_split_pairs"](squares, 5, ["A", "B"]) is squares


def test_three_taps_per_square_and_opt_in_setup_trimming(tmp_path, monkeypatch):
    rows, expected = label_simulated_grid(
        tmp_path, monkeypatch, taps=3, setup=True, options=("--taps", "3", "--trim-setup-taps")
    )
    assert [row["label"] for row in rows] == expected
    rejected = (tmp_path / NEW_SESSION / "continuous_rejected.csv").read_text()
    assert rejected.count("isolated run outside the tapping sequence") == 1


def test_shared_clock_labels_four_boards_and_irregular_groups(tmp_path, monkeypatch):
    positions = {**POSITIONS, "D": (110, 10)}
    tap_offsets = [(0.0, 0.71), (0.0,), (0.0, 0.41, 0.83)] + [(0.0, 0.69)] * 5
    starts = [0.6, 2.3, 3.06, 5.0, 7.3, 9.0, 10.7, 12.4]
    seconds = np.array([start + offset for start, offsets in zip(starts, tap_offsets) for offset in offsets])
    grid = np.repeat(GRID, [len(offsets) for offsets in tap_offsets], axis=0)
    centres = (grid + 0.5) * PITCH
    delays = {board: np.linalg.norm(centres - position, axis=1) * 10 / 600 for board, position in positions.items()}
    fields = simulate_take(np.random.default_rng(42), seconds, delays, imu_offset_ms=50)
    fields["D"]["audio_host_time"] += 0.012
    start = round((seconds[2] * 1000 + delays["D"][2] - 81) * 16)
    fields["D"]["audio"][start - 16 : start + 800] //= 6
    write_take(tmp_path, NEW_SESSION, "continuous", "150001", fields)

    labels = label_pass(tmp_path / NEW_SESSION, "continuous", monkeypatch, positions)

    assert [row["label"] for row in labels] == [f"p{column:02d}_{row:02d}" for column, row in grid]
    assert [int(row["tap"]) for row in labels] == [
        number for offsets in tap_offsets for number in range(1, len(offsets) + 1)
    ]
    assert all(float(row["onset_D"]) > 0 for row in labels)
    assert labels[2]["reason"].startswith("weak tap")
    np.testing.assert_allclose(
        [float(row["time_difference_D_A_ms"]) for row in labels], delays["D"] - delays["A"], atol=0.15
    )
    raw, point_labels = load_recordings(tmp_path)
    assert len(point_labels) == len(GRID)
    assert raw["time_source"].tolist() == ["sync_frames"] * len(seconds)
    assert len(raw["audio_D"]) == len(seconds)


def test_session_two_pipeline(tmp_path, monkeypatch):
    generator = np.random.default_rng(42)
    new_folder = tmp_path / NEW_SESSION
    new_folder.mkdir()
    save_take = runpy.run_path(str(SCRIPTS / "record.py"))["save_take"]
    arguments = SimpleNamespace(condition="finger", operator="test", notes="")

    def save(label, stamp, fields):
        readers = {board: SimpleNamespace(info=values["info"]) for board, values in fields.items()}
        takes = {
            board: Take(**{key: value for key, value in values.items() if key not in ("fs", "info")})
            for board, values in fields.items()
        }
        save_take(new_folder, label, takes, readers, {}, arguments, stamp=stamp)

    # Keep the real board positions on a smaller grid that still spans the whole table.
    delays = {board: np.linalg.norm(CENTRES - position, axis=1) * 10 / 600 for board, position in POSITIONS.items()}
    for pass_number, rhythm in enumerate((CONTINUOUS_SECONDS, FAST_CONTINUOUS_SECONDS), 1):
        label = f"sequence_pass{pass_number}_2taps_rowmajor"
        seconds = rhythm + PASS_SHIFT_SECONDS * pass_number
        simulated = simulate_take(generator, seconds, delays, imu_offset_ms=75 * pass_number)
        save(label, f"15000{pass_number}", simulated)
        rows = label_pass(new_folder, label, monkeypatch)
        assert [row["label"] for row in rows] == CONTINUOUS_LABELS
        assert [row["tap"] for row in rows] == ["1", "2"] * len(GRID)

    # Include impulses in the noise take so that only its name keeps it out of the dataset.
    guided_delays = {"A": 0.0, "B": 2.0, "C": 4.0}
    save(
        "noise_objects",
        "150003",
        simulate_take(generator, GUIDED_SECONDS, guided_delays, imu_offset_ms=225, drift=False),
    )
    guided_labels = ["p02_00", "p00_00", "p04_02"]
    for index, label in enumerate(guided_labels, 4):
        save(
            label,
            f"15000{index}",
            simulate_take(generator, GUIDED_SECONDS, guided_delays, imu_offset_ms=75 * index, drift=False),
        )

    raw, labels = load_recordings(tmp_path)
    expected_labels = [label for label in sorted(guided_labels) for _ in GUIDED_SECONDS] + CONTINUOUS_LABELS * 2
    assert labels == sorted(set(expected_labels))
    assert np.asarray(labels)[raw["y"]].tolist() == expected_labels
    assert raw["time_source"].tolist() == ["sync_frames"] * len(expected_labels)
    guided_count = len(guided_labels) * len(GUIDED_SECONDS)
    first_pass, second_pass = np.split(raw["t_A"][guided_count:], 2)
    expected_shift = FAST_CONTINUOUS_SECONDS - CONTINUOUS_SECONDS + PASS_SHIFT_SECONDS
    np.testing.assert_allclose(second_pass - first_pass, expected_shift * 1000, atol=0.075, rtol=0)
    for board in BOARDS[1:]:
        # Guided onsets use 2 ms frames. Keep their simulated arrivals at the same phase of the frame on each board.
        expected = np.r_[
            np.full(guided_count, guided_delays[board] - guided_delays["A"]),
            np.tile(delays[board] - delays["A"], 2),
        ]
        np.testing.assert_allclose(raw[f"t_{board}"] - raw["t_A"], expected, atol=0.075, rtol=0)
    for board in BOARDS:
        np.testing.assert_allclose(np.argmax(raw[f"imu_{board}"][:, :, 0], axis=1), IMU_PRE, atol=1, rtol=0)

    old_label = "sequence_all_2taps_rowmajor"
    old_boards = simulate_take(generator, CONTINUOUS_SECONDS, delays, imu_offset_ms=0, sync=False)
    write_take(tmp_path, OLD_SESSION, old_label, "150000", old_boards)
    label_pass(tmp_path / OLD_SESSION, old_label, monkeypatch)

    sweep_raw, sweep_labels = load_raw(str(tmp_path))
    assert sweep_labels == labels
    assert np.asarray(sweep_labels)[sweep_raw["y"]].tolist() == CONTINUOUS_LABELS + expected_labels
    assert sweep_raw["group"].tolist() == [OLD_SESSION] * len(CONTINUOUS_LABELS) + [NEW_SESSION] * len(expected_labels)
    assert sweep_raw["time_source"].tolist() == ["host_arrival_time"] * len(CONTINUOUS_LABELS) + ["sync_frames"] * len(
        expected_labels
    )

    dataset = Dataset(sweep_raw, sweep_labels)
    data = dataset.for_configuration(Configuration(BOARDS, "both", True, (2, 1), "knn"))
    assert data.grouping == "point"
    shared_point = np.flatnonzero(data.groups == sweep_labels.index("p00_00"))
    assert set(sweep_raw["group"][shared_point]) == {OLD_SESSION, NEW_SESSION}
    for train, test in make_folds(data.y, data.groups, n_splits=2, seed=0):
        assert not set(data.groups[train]) & set(data.groups[test])
        assert np.isin(shared_point, test).sum() in (0, len(shared_point))
