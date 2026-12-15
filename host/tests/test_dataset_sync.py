"""`load_recordings` with and without sync frames."""

import numpy as np
import pytest
from simulation import TAP_SECONDS, board_arrays, write_take

from touchwood import sweep
from touchwood.dataset import load_recordings


def test_onset_times_on_the_shared_clock(tmp_path):
    rng = np.random.default_rng(0)
    # Board B hears every tap 1.5 ms after board A.
    a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0)
    b = board_arrays(rng, start_ms=120.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5)
    write_take(tmp_path, "s1", "p00_00", "101010", {"A": a, "B": b})
    raw, labels = load_recordings(tmp_path)
    assert labels == ["p00_00"]
    n = len(raw["y"])
    assert n >= 8
    difference_ms = raw["t_B"] - raw["t_A"]
    assert raw["t_A"].shape == (n,)
    # The detector works on blocks of 2 ms: the difference is right to about that.
    assert np.median(difference_ms) == pytest.approx(1.5, abs=2.0)
    assert np.all(np.abs(difference_ms - 1.5) <= 2.5)
    # The spacing of the taps on the shared clock is the spacing of the taps in the simulation.
    expected = np.diff(np.sort(TAP_SECONDS)) * 1000.0
    assert np.diff(raw["t_A"]) == pytest.approx(expected[: n - 1], abs=5.0)


def test_recordings_without_sync_frames_still_load(tmp_path):
    rng = np.random.default_rng(1)
    a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0, sync=False)
    b = board_arrays(rng, start_ms=120.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5, sync=False)
    write_take(tmp_path, "s1", "p00_00", "101010", {"A": a, "B": b})
    raw, _ = load_recordings(tmp_path)
    assert "audio_A" in raw and np.isfinite(raw["t_A"]).all() and np.isfinite(raw["t_B"]).all()


def test_recording_with_empty_sync_arrays_uses_host_time(tmp_path):
    rng = np.random.default_rng(12)
    boards = {
        name: board_arrays(rng, start_ms=start_ms, timer_ppm=0, taps=[0.6, 1.2], delay_ms=0, blocks=150)
        for name, start_ms in (("A", 0), ("B", 28))
    }
    for fields in boards.values():
        for name in fields:
            if name.startswith("sync_"):
                fields[name] = fields[name][:0]
    write_take(tmp_path, "s1", "p00_00", "101010", boards)

    raw, _ = load_recordings(tmp_path)
    assert raw["time_source"].tolist() == ["host_arrival_time", "host_arrival_time"]
    assert np.isfinite(raw["t_A"]).all() and np.isfinite(raw["t_B"]).all()


def test_mixed_sync_and_host_time_does_not_mix_clocks(tmp_path):
    rng = np.random.default_rng(11)
    a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0, sync=True)
    b = board_arrays(rng, start_ms=120.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5, sync=False)
    write_take(tmp_path, "s1", "p00_00", "101010", {"A": a, "B": b})
    raw, _ = load_recordings(tmp_path)
    assert np.isfinite(raw["t_A"]).all() and np.isfinite(raw["t_B"]).all()
    assert np.all(raw["time_source"] == "host_arrival_time")


def test_a_take_without_sync_frames_uses_host_time(tmp_path):
    rng = np.random.default_rng(2)
    for stamp, sync in (("101010", True), ("101111", False)):
        a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0, sync=sync)
        b = board_arrays(rng, start_ms=120.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5, sync=sync)
        write_take(tmp_path, "s1", "p00_00", stamp, {"A": a, "B": b})
    raw, _ = load_recordings(tmp_path)
    assert len(raw["t_A"]) == len(raw["y"])
    assert np.isfinite(raw["t_A"]).all() and np.isfinite(raw["t_B"]).all()


def test_a_take_that_cannot_be_aligned_uses_available_host_time(tmp_path):
    rng = np.random.default_rng(3)
    for stamp, host_time in (("101010", True), ("101111", False)):
        a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0, host_time=host_time)
        b = board_arrays(rng, start_ms=3100.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5, host_time=host_time)
        write_take(tmp_path, "s1", "p00_00", stamp, {"A": a, "B": b})
    raw, _ = load_recordings(tmp_path)
    finite = np.isfinite(raw["t_A"])
    assert finite[:7].all() and not finite[7:].any()


def test_a_take_with_a_hidden_overrun_keeps_its_shared_time(tmp_path):
    rng = np.random.default_rng(4)
    a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0)
    b = board_arrays(rng, start_ms=120.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5, lost=(100,))
    write_take(tmp_path, "s1", "p00_00", "101010", {"A": a, "B": b})
    raw, _ = load_recordings(tmp_path)
    assert np.all(np.abs(raw["t_B"] - raw["t_A"] - 1.5) <= 2.5)


def test_a_take_with_an_unreliable_clock_uses_host_time(tmp_path):
    rng = np.random.default_rng(5)
    for stamp, index in (("101010", True), ("101111", False)):
        a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0)
        b = board_arrays(rng, start_ms=120.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5, lost=(100,))
        if not index:
            del b["sync_block"]  # the index does not show the overrun: the fit of board B is not reliable
        write_take(tmp_path, "s1", "p00_00", stamp, {"A": a, "B": b})
    raw, _ = load_recordings(tmp_path)
    finite = np.isfinite(raw["t_A"])
    assert finite.all()
    assert np.array_equal(finite, np.isfinite(raw["t_B"]))


def test_a_take_aligned_far_from_the_host_times_uses_host_time(tmp_path):
    rng = np.random.default_rng(6)
    for stamp, shift_s in (("101010", 0.0), ("101111", 0.05)):
        a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0)
        b = board_arrays(rng, start_ms=120.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5)
        b["audio_host_time"] = b["audio_host_time"] + shift_s  # 50 ms: above the alignment tolerance
        write_take(tmp_path, "s1", "p00_00", stamp, {"A": a, "B": b})
    raw, _ = load_recordings(tmp_path)
    finite = np.isfinite(raw["t_A"])
    assert finite.all()
    assert np.array_equal(finite, np.isfinite(raw["t_B"]))


def test_window_start_times_follow_the_onset_times(tmp_path):
    rng = np.random.default_rng(0)
    a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0)
    b = board_arrays(rng, start_ms=120.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5)
    write_take(tmp_path, "s1", "p00_00", "101010", {"A": a, "B": b})
    raw, _ = load_recordings(tmp_path)
    # The window starts 80 samples (5 ms) before the onset, rounded to a sample (at most 0.5 sample = 0.03 ms).
    for board in "AB":
        assert raw[f"t_{board}"] - raw[f"ws_{board}"] == pytest.approx(5.0, abs=0.04)


def test_window_start_times_need_sync_frames(tmp_path):
    rng = np.random.default_rng(1)
    a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0, sync=False)
    b = board_arrays(rng, start_ms=120.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5, sync=False)
    write_take(tmp_path, "s1", "p00_00", "101010", {"A": a, "B": b})
    raw, _ = load_recordings(tmp_path)
    assert np.isfinite(raw["t_A"]).all()  # the host arrival time is available ...
    assert np.isnan(raw["ws_A"]).all() and np.isnan(raw["ws_B"]).all()  # ... but too coarse for a waveform delay


def test_window_start_times_include_the_margin(tmp_path):
    rng = np.random.default_rng(0)
    a = board_arrays(rng, start_ms=0.0, timer_ppm=+40, taps=TAP_SECONDS, delay_ms=0.0)
    b = board_arrays(rng, start_ms=120.0, timer_ppm=-25, taps=TAP_SECONDS, delay_ms=1.5)
    write_take(tmp_path, "s1", "p00_00", "101010", {"A": a, "B": b})
    margin = 32  # samples on each side of the window
    raw, _ = load_recordings(tmp_path, audio_margin=margin)
    assert raw["audio_A"].shape[1] == 800 + 2 * margin
    # The window starts 80 samples (5 ms) plus the margin (2 ms) before the onset.
    for board in "AB":
        assert raw[f"t_{board}"] - raw[f"ws_{board}"] == pytest.approx(5.0 + margin / 16, abs=0.04)


def test_guided_point_take_with_exactly_two_taps_forms_one_pair(tmp_path):
    rng = np.random.default_rng(7)

    def boards(taps):
        return {
            name: board_arrays(rng, start_ms=start_ms, timer_ppm=ppm, taps=taps, delay_ms=delay)
            for name, start_ms, ppm, delay in (("A", 0.0, 40, 0.0), ("B", 120.0, -25, 1.5))
        }

    # One natural double tap: two taps 0.4 s apart in one guided point take.
    write_take(tmp_path, "s1", "p03_02", "101010", boards([1.0, 1.4]))
    # Three taps in one guided point take: no pair (a run must have exactly two rows).
    write_take(tmp_path, "s1", "p05_04", "101011", boards([1.0, 2.0, 3.0]))
    # A guided take whose label is not a tap point (for example --zones 8): no pair.
    write_take(tmp_path, "s1", "z3", "101012", boards([1.0, 1.4]))
    raw, labels = load_recordings(tmp_path)
    assert labels == ["p03_02", "p05_04", "z3"]
    assert raw["take_label"].tolist() == ["p03_02"] * 2 + ["p05_04"] * 3 + ["z3"] * 2
    assert raw["tap_pair"].tolist() == [0, 0, -1, -1, -1, -1, -1]
    assert sweep.Dataset(raw, labels).pairs.tolist() == [[0, 1]]
