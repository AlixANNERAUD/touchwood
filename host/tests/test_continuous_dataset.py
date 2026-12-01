"""Continuous-take labels, host-time alignment, and IMU loading."""

import csv

import numpy as np
import pytest
from simulation import board_arrays, write_take

from touchwood.dataset import load_recordings, prepare
from touchwood.model import IMU_LEN


def _with_imu(fields, sample_count):
    fields = dict(fields)
    blocks = len(fields["seq"])
    fields["audio_timestamp"] = (np.arange(blocks, dtype=np.uint32) * 256 * 1000 // 16).astype(np.uint32)
    fields["imu"] = np.zeros((sample_count, 6), dtype=np.int16)
    fields["imu_frame_seq"] = np.arange(0, sample_count, 100, dtype=np.uint32)
    fields["imu_frame_len"] = np.full(len(fields["imu_frame_seq"]), 100, dtype=np.uint32)
    fields["imu_frame_timestamp"] = (fields["imu_frame_seq"] * 1000).astype(np.uint32)
    return fields


def test_continuous_labels_host_time_and_imu(tmp_path):
    rng = np.random.default_rng(42)
    a = _with_imu(board_arrays(rng, start_ms=0, timer_ppm=0, taps=[1.0, 2.0], delay_ms=0, sync=False), 10000)
    b = _with_imu(board_arrays(rng, start_ms=30, timer_ppm=0, taps=[1.0, 2.0], delay_ms=1.5, sync=False), 10000)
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
    assert raw["audio_A"].shape == (2, 800)
    assert raw["imu_A"].shape == (2, IMU_LEN, 6)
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
    assert "imu_A" not in prepare(raw, ("A", "B"), use_imu=True)
