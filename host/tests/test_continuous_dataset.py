"""Continuous-take labels, host-time alignment, and IMU loading."""

import csv

import numpy as np
import pytest
from simulation import board_arrays, write_take

from touchwood import dataset, sweep
from touchwood.dataset import IMU_PRE, load_recordings, prepare
from touchwood.model import IMU_LEN


def _with_imu(fields, sample_count):
    fields = dict(fields)
    blocks = len(fields["seq"])
    fields["audio_timestamp"] = ((np.arange(blocks, dtype=np.uint32) + 1) * 256 * 1000 // 16).astype(np.uint32)
    fields["imu"] = np.zeros((sample_count, 6), dtype=np.int16)
    fields["imu_frame_seq"] = np.arange(0, sample_count, 100, dtype=np.uint32)
    fields["imu_frame_len"] = np.full(len(fields["imu_frame_seq"]), 100, dtype=np.uint32)
    fields["imu_frame_timestamp"] = ((fields["imu_frame_seq"] + fields["imu_frame_len"] - 1) * 1000).astype(np.uint32)
    return fields


def test_continuous_labels_host_time_and_imu(tmp_path):
    rng = np.random.default_rng(42)
    a = _with_imu(board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0, 2.0], delay_ms=0, sync=False), 10000)
    b = _with_imu(board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0, 2.0], delay_ms=1.5, sync=False), 10000)
    a["imu"][1000, 0] = 1000
    write_take(tmp_path, "s1", "continuous", "1", {"A": a, "B": b})
    starts_a = [round((seconds * 1000 - 0) * 16) for seconds in (1.0, 2.0)]
    starts_b = [round((seconds * 1000 + 1.5 - 30) * 16) for seconds in (1.0, 2.0)]
    with (tmp_path / "s1" / "continuous_labels.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["label", "tap", "onset_A", "onset_B"])
        writer.writeheader()
        for index, (onset_a, onset_b) in enumerate(zip(starts_a, starts_b), 1):
            writer.writerow({"label": f"p00_0{index}", "tap": 1, "onset_A": onset_a, "onset_B": onset_b})
    raw, labels = load_recordings(tmp_path, boards=("A", "B"))
    assert labels == ["p00_01", "p00_02"]
    assert raw["condition"].tolist() == ["unknown", "unknown"]
    assert raw["confidence"].tolist() == ["ungraded", "ungraded"]
    assert raw["take_label"].tolist() == ["continuous", "continuous"]
    assert raw["take_stamp"].tolist() == ["1", "1"]
    assert raw["audio_A"].shape == (2, 800)
    assert raw["onset_A"].tolist() == starts_a
    assert raw["onset_B"].tolist() == starts_b
    assert raw["imu_A"].shape == (2, IMU_LEN, 6)
    assert int(np.nanargmax(np.abs(raw["imu_A"][0, :, 0]))) == 4
    assert np.all(raw["time_source"] == "host_arrival_time")
    assert np.median(raw["t_B"] - raw["t_A"]) == pytest.approx(1.5, abs=0.2)
    assert prepare(raw, ("A", "B"), use_imu=True)["imu_A"].shape == (2, 1, IMU_LEN, 6)


def test_take_without_imu_is_loadable_and_prepare_skips_it(tmp_path):
    rng = np.random.default_rng(43)
    a = board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False)
    b = board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False)
    write_take(tmp_path, "s1", "p00_00", "1", {"A": a, "B": b})
    raw, _ = load_recordings(tmp_path, boards=("A", "B"))
    assert "imu_A" not in raw
    assert set(raw["confidence"]) == {"ungraded"}
    assert set(raw["tap_pair"]) == {-1}
    assert "imu_A" not in prepare(raw, ("A", "B"), use_imu=True)


def test_sweep_loader_preserves_single_session_windows_and_features(tmp_path):
    generator = np.random.default_rng(42)
    boards = {
        name: _with_imu(
            board_arrays(
                generator, start_ms=5 * index, timer_ppm=0, taps=[1.0, 2.0], delay_ms=index, sync=False, blocks=150
            ),
            3000,
        )
        for index, name in enumerate(("A", "B", "C", "D"))
    }
    common = ("A", "B", "C")
    write_take(tmp_path, "first", "p00_00", "1", {name: boards[name] for name in common})
    expected, expected_labels = load_recordings(
        tmp_path, audio_margin=sweep.AUGMENT_AUDIO_SHIFT_SAMPLES, imu_margin=sweep.AUGMENT_IMU_SHIFT_SAMPLES
    )
    actual, actual_labels = sweep.load_raw(str(tmp_path))
    assert actual_labels == expected_labels
    assert set(actual) == set(expected)
    assert len(actual["y"]) == 2
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    configuration = sweep.Configuration(common, "both", True, (4, 2), "knn")
    expected_data = sweep.Dataset(expected, expected_labels).for_configuration(configuration)
    actual_data = sweep.Dataset(actual, actual_labels).for_configuration(configuration)
    np.testing.assert_array_equal(actual_data.matrix, expected_data.matrix)

    write_take(tmp_path, "second", "p00_01", "1", boards)
    combined = sweep.Dataset(*sweep.load_raw(str(tmp_path)))
    combined_data = combined.for_configuration(configuration)
    assert len(combined_data.rows) == 4
    np.testing.assert_allclose(combined_data.matrix[combined.sessions == "first"], expected_data.matrix)
    np.testing.assert_array_equal(combined.rows_for(("A", "D"), uses_imu=True), [2, 3])
    assert combined.labels == ["p00_00", "p00_01"]


def test_imu_fits_do_not_survive_the_take_when_an_array_dictionary_id_is_reused(tmp_path, monkeypatch):
    rng = np.random.default_rng(52)
    for offset in (0, 100, 200):
        fields = _with_imu(
            board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0], delay_ms=0, blocks=150),
            2400,
        )
        fields["imu_frame_timestamp"] += offset * 1000
        fields["imu"][1000 - offset, 0] = 1000
        write_take(tmp_path, "s1", "p00_00", f"{offset:06d}", {"A": fields})

    # Simulate Python reusing the first dictionary's identifier after it is released.
    monkeypatch.setattr(dataset, "id", lambda fields: int(fields["imu_frame_timestamp"][0] == 199_000), raising=False)
    raw, _ = load_recordings(tmp_path)
    assert np.argmax(raw["imu_A"][:, :, 0], axis=1).tolist() == [IMU_PRE] * 3


def test_confidence_filter_and_sync_priority(tmp_path):
    rng = np.random.default_rng(44)
    a = board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0, 2.0], delay_ms=0)
    b = board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0, 2.0], delay_ms=1.5)
    write_take(tmp_path, "s1", "continuous", "2", {"A": a, "B": b})
    starts_a = [16000, 32000]
    starts_b = [round((1000 + 1.5 - 30) * 16), round((2000 + 1.5 - 30) * 16)]
    with (tmp_path / "s1" / "continuous_labels.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["label", "confidence", "onset_A", "onset_B"])
        writer.writeheader()
        writer.writerow({"label": "p00_00", "confidence": "low", "onset_A": starts_a[0], "onset_B": starts_b[0]})
        writer.writerow({"label": "p00_01", "confidence": "High", "onset_A": starts_a[1], "onset_B": starts_b[1]})
    raw, _ = load_recordings(tmp_path, boards=("A", "B"), min_confidence="high")
    assert len(raw["y"]) == 1
    assert raw["confidence"].tolist() == ["high"]
    assert raw["time_source"].tolist() == ["sync_frames"]


def test_take_metadata_matches_label_and_stamp_and_pairs_precede_filtering(tmp_path):
    rng = np.random.default_rng(42)
    board = board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1, 2], delay_ms=0, sync=False)
    for stamp in ("1", "2"):
        write_take(tmp_path, "s1", "continuous", stamp, {"A": board})
    folder = tmp_path / "s1"
    (folder / "takes.csv").write_text("label,stamp,condition\ncontinuous,1,knuckle\nother,2,finger\n")
    (folder / "continuous_1_labels.csv").write_text("label,confidence,onset_A\np00_00,low,16000\np00_00,high,32000\n")
    (folder / "continuous_2_labels.csv").write_text(
        "label,confidence,onset_A\np00_00,high,16000\np00_01,high,24000\np00_00,high,32000\n"
    )
    raw, labels = load_recordings(tmp_path)
    assert raw["condition"].tolist() == ["knuckle", "knuckle", "unknown", "unknown", "unknown"]
    assert raw["take_stamp"].tolist() == ["1", "1", "2", "2", "2"]
    assert raw["tap_pair"].tolist() == [0, 0, -1, -1, -1]
    assert sweep.Dataset(raw, labels).pairs.tolist() == [[0, 1]]
    filtered, labels = load_recordings(tmp_path, min_confidence="high")
    assert filtered["tap_pair"].tolist() == [0, -1, -1, -1]
    assert len(sweep.Dataset(filtered, labels).pairs) == 0


def test_sequence_gap_is_rejected_with_a_clear_error(tmp_path):
    rng = np.random.default_rng(45)
    a = board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False)
    b = board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False)
    a["seq"] = a["seq"].copy()
    a["seq"][100:] += 1
    write_take(tmp_path, "s1", "p00_00", "3", {"A": a, "B": b})
    with pytest.raises(FileNotFoundError, match="no usable takes"):
        load_recordings(tmp_path, boards=("A", "B"))


def test_dropped_imu_frame_is_rejected_with_a_clear_error(tmp_path):
    rng = np.random.default_rng(46)
    a = _with_imu(board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False), 10000)
    b = _with_imu(board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False), 10000)
    a["imu_frame_seq"] = a["imu_frame_seq"].copy()
    a["imu_frame_seq"][20:] += 1
    write_take(tmp_path, "s1", "p00_00", "4", {"A": a, "B": b})
    with pytest.raises(FileNotFoundError, match="no usable takes"):
        load_recordings(tmp_path, boards=("A", "B"))


def test_missing_label_onset_column_is_clear(tmp_path):
    rng = np.random.default_rng(47)
    a = board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False)
    b = board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False)
    write_take(tmp_path, "s1", "continuous", "5", {"A": a, "B": b})
    (tmp_path / "s1" / "continuous_labels.csv").write_text("label,onset_A\np00_00,16000\n")
    with pytest.raises(ValueError, match="no onset columns"):
        load_recordings(tmp_path, boards=("A", "B"))


def test_nan_imu_rows_are_removed_before_prepare(tmp_path):
    rng = np.random.default_rng(48)
    a = _with_imu(board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0, 2.0], delay_ms=0, sync=False), 10000)
    b = _with_imu(board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0, 2.0], delay_ms=0, sync=False), 10000)
    write_take(tmp_path, "s1", "continuous", "6", {"A": a, "B": b})
    with (tmp_path / "s1" / "continuous_labels.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["label", "onset_A", "onset_B"])
        writer.writeheader()
        writer.writerow({"label": "p00_00", "onset_A": 16000, "onset_B": 16000})
        writer.writerow({"label": "p00_01", "onset_A": 180000, "onset_B": 180000})
    raw, _ = load_recordings(tmp_path, boards=("A", "B"))
    prepared = prepare(raw, ("A", "B"), use_imu=True)
    assert prepared["audio_A"].shape[0] == 1
    assert len(raw["y"]) == len(raw["confidence"]) == len(raw["t_A"]) == 1
    assert {len(value) for value in raw.values() if np.asarray(value).ndim > 0} == {1}
    kept, _ = load_recordings(tmp_path, boards=("A", "B"), drop_invalid_imu=False)
    assert len(kept["y"]) == 2 and not kept["imu_valid"].all()
    bad = dict(raw)
    bad["imu_A"] = raw["imu_A"].astype(float)
    bad["imu_A"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        prepare(bad, ("A", "B"), use_imu=True)


def test_host_time_uses_sync_block_after_hidden_audio_overrun(tmp_path):
    rng = np.random.default_rng(49)
    a = board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0, 2.5], delay_ms=0, lost=(100,))
    b = board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0, 2.5], delay_ms=0)
    for field in ("sync_end_ticks", "sync_frame", "sync_sof_ticks"):
        del a[field]
    write_take(tmp_path, "s1", "continuous", "7", {"A": a, "B": b})
    onset_a = [16000, 40000 - 256]
    onset_b = [15520, 39520]
    with (tmp_path / "s1" / "continuous_labels.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["label", "onset_A", "onset_B"])
        writer.writeheader()
        for index in range(2):
            writer.writerow({"label": f"p00_0{index}", "onset_A": onset_a[index], "onset_B": onset_b[index]})
    raw, _ = load_recordings(tmp_path, boards=("A", "B"))
    assert raw["t_A"][1] - raw["t_A"][0] == pytest.approx(1500, abs=3)


def test_loader_rejects_imu_from_recorded_fifo_overrun(tmp_path):
    rng = np.random.default_rng(50)
    a = _with_imu(board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False), 10000)
    b = _with_imu(board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False), 10000)
    a["imu_frame_overrun"] = np.zeros(len(a["imu_frame_seq"]), dtype=bool)
    a["imu_frame_overrun"][0] = True
    write_take(tmp_path, "s1", "continuous", "8", {"A": a, "B": b})
    with (tmp_path / "s1" / "continuous_labels.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["label", "onset_A", "onset_B"])
        writer.writeheader()
        writer.writerow({"label": "p00_00", "onset_A": 16000, "onset_B": 16000})
    raw, _ = load_recordings(tmp_path, boards=("A", "B"))
    assert len(raw["y"]) == 1 and "imu_A" not in raw


def test_an_overrun_take_keeps_the_imu_of_the_other_takes(tmp_path):
    rng = np.random.default_rng(51)
    for stamp, overrun in (("8", False), ("9", True)):
        a = _with_imu(board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False), 10000)
        b = _with_imu(board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0], delay_ms=0, sync=False), 10000)
        a["imu_frame_overrun"] = np.zeros(len(a["imu_frame_seq"]), dtype=bool)
        a["imu_frame_overrun"][0] = overrun
        write_take(tmp_path, "s1", f"continuous{stamp}", stamp, {"A": a, "B": b})
        with (tmp_path / "s1" / f"continuous{stamp}_labels.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["label", "onset_A", "onset_B"])
            writer.writeheader()
            writer.writerow({"label": "p00_00", "onset_A": 16000, "onset_B": 16000})
    kept, _ = load_recordings(tmp_path, boards=("A", "B"), drop_invalid_imu=False)
    assert "imu_A" in kept and "imu_B" in kept
    assert kept["imu_valid"].tolist().count(False) == 1
    assert all(len(value) == len(kept["y"]) for value in kept.values() if isinstance(value, np.ndarray))
    raw, _ = load_recordings(tmp_path, boards=("A", "B"))
    assert len(raw["y"]) == 1 and raw["imu_valid"].all() and np.isfinite(raw["imu_A"]).all()
    assert all(len(value) == len(raw["y"]) for value in raw.values() if isinstance(value, np.ndarray))
