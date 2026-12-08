"""Tests of the SOF synchronisation (touchwood/sync.py) on simulated boards (tests/simulation.py)."""

import numpy as np
import pytest
from simulation import SimulatedBoard, simulate

from touchwood.sync import (
    FRAME_WRAP,
    TICK_WRAP,
    TICKS_PER_FRAME,
    align,
    delay_samples,
    fit_clock,
    robust_line,
    unwrap_frames,
    unwrap_ticks,
)

TOLERANCE_US = 5.0


def fit(board: SimulatedBoard, with_host_time: bool = True, with_block: bool = True):
    host = board.audio_host_time if with_host_time else None
    block = board.sync_block if with_block else None
    return fit_clock(
        board.seq, board.sync_seq, board.sync_end_ticks, board.sync_frame, board.sync_sof_ticks, host, block
    )


def worst_difference_us(a: SimulatedBoard, b: SimulatedBoard, clock_a, clock_b, taps: list[float]) -> float:
    """Largest error of the time difference between two boards for events at known host times."""
    errors = [(float(clock_b.frames(b.index_at(t))) - float(clock_a.frames(a.index_at(t)))) * 1000.0 for t in taps]
    return float(np.max(np.abs(errors)))


TAPS = [1500.0, 3333.3, 5000.01, 9000.7, 12000.123]


def test_two_boards_with_different_clock_rates():
    rng = np.random.default_rng(1)
    a = simulate(rng, start_ms=0.0, timer_ppm=+40, first_frame=100, timer_start=12345)
    b = simulate(rng, start_ms=250.0, timer_ppm=-25, first_frame=100, timer_start=999_999)
    clocks = {"A": fit(a), "B": fit(b)}
    align(clocks)
    # The simulated audio clock and timer have the same rate, as on the board.
    assert clocks["A"].audio_ppm == pytest.approx(0, abs=2)
    assert clocks["B"].audio_ppm == pytest.approx(0, abs=2)
    assert clocks["A"].usb_ppm == pytest.approx(40, abs=2)
    assert clocks["B"].usb_ppm == pytest.approx(-25, abs=2)
    assert worst_difference_us(a, b, clocks["A"], clocks["B"], TAPS) < TOLERANCE_US


def test_audio_and_timer_clocks_may_differ():
    rng = np.random.default_rng(2)
    a = simulate(rng, start_ms=0.0, timer_ppm=+40, audio_ppm=+10, first_frame=7)
    b = simulate(rng, start_ms=10.0, timer_ppm=-25, audio_ppm=-60, first_frame=7)
    clocks = {"A": fit(a), "B": fit(b)}
    align(clocks)
    assert clocks["A"].audio_ppm == pytest.approx(40 - 10, abs=2)
    assert clocks["B"].audio_ppm == pytest.approx(-25 + 60, abs=2)
    assert worst_difference_us(a, b, clocks["A"], clocks["B"], TAPS) < TOLERANCE_US


def test_frame_counter_and_timer_wrap():
    rng = np.random.default_rng(3)
    # 16 s of audio: eight wraps of the frame counter. The timer starts 3 s before its wrap (4.5 min).
    start = TICK_WRAP - 3 * 16_000_000
    a = simulate(rng, start_ms=0.0, timer_ppm=+40, first_frame=2000, timer_start=start)
    b = simulate(rng, start_ms=0.0, timer_ppm=-25, first_frame=2000, timer_start=TICK_WRAP - 1000)
    assert a.sync_end_ticks.min() < 2**20 and a.sync_end_ticks.max() > 2**31  # the timer wrapped
    assert (np.diff(a.sync_frame.astype(int)) < 0).sum() >= 7  # the frame counter wrapped
    clocks = {"A": fit(a), "B": fit(b)}
    align(clocks)
    assert worst_difference_us(a, b, clocks["A"], clocks["B"], TAPS) < TOLERANCE_US


def test_boards_start_more_than_one_frame_period_apart():
    rng = np.random.default_rng(4)
    a = simulate(rng, start_ms=0.0, timer_ppm=+40, first_frame=5)
    b = simulate(rng, start_ms=5300.0, timer_ppm=-25, first_frame=5)  # 2.6 wraps later
    clocks = {"A": fit(a), "B": fit(b)}
    residual = align(clocks)
    assert abs(residual["B"]) < 5.0  # milliseconds: the host arrival times choose the right period
    assert clocks["B"].frame_offset % FRAME_WRAP == 0
    assert worst_difference_us(a, b, clocks["A"], clocks["B"], [6000.0, 9000.5, 12000.25]) < TOLERANCE_US


def test_dropped_blocks_do_not_shift_the_time():
    rng = np.random.default_rng(5)
    lost = tuple(range(300, 520)) + (700, 701, 905)  # 3.5 s without data, then single blocks
    a = simulate(rng, start_ms=0.0, timer_ppm=+40, first_frame=1, dropped=lost)
    b = simulate(rng, start_ms=0.0, timer_ppm=-25, first_frame=1, dropped=(100, 640, 641, 642))
    clocks = {"A": fit(a), "B": fit(b)}
    align(clocks)
    taps = [1500.0, 12000.123, 14000.9]  # before and after the gaps
    assert worst_difference_us(a, b, clocks["A"], clocks["B"], taps) < TOLERANCE_US


def test_hidden_overrun_does_not_shift_the_time():
    rng = np.random.default_rng(12)
    a = simulate(rng, start_ms=0.0, timer_ppm=+40, first_frame=1)
    b = simulate(rng, start_ms=0.0, timer_ppm=-25, first_frame=1, lost=(600,))
    assert b.seq[599] == 599 and b.seq[600] == 600 and b.block[600] == 601  # no gap in the sequence numbers
    clocks = {"A": fit(a), "B": fit(b)}
    align(clocks)
    assert clocks["B"].hidden_lost == 1
    assert clocks["B"].reliable and clocks["B"].rejected == 0
    assert np.array_equal(clocks["B"].audio_block, b.block)  # every block gets its true hardware index
    assert any("overrun" in w for w in clocks["B"].warnings)
    taps = [1500.0, 9000.7, 9650.0, 12000.123, 14000.9]  # before and after the overrun
    assert worst_difference_us(a, b, clocks["A"], clocks["B"], taps) < TOLERANCE_US


def test_several_overruns():
    rng = np.random.default_rng(13)
    a = simulate(rng, start_ms=0.0, timer_ppm=+40, first_frame=1, lost=(200, 201, 700))
    b = simulate(rng, start_ms=0.0, timer_ppm=-25, first_frame=1, lost=(50, 900))
    clocks = {"A": fit(a), "B": fit(b)}
    align(clocks)
    assert clocks["A"].hidden_lost == 3 and clocks["B"].hidden_lost == 2
    taps = [500.0, 5000.3, 8000.7, 12000.123, 15000.5]
    assert worst_difference_us(a, b, clocks["A"], clocks["B"], taps) < TOLERANCE_US


def test_missing_block_index_is_reported():
    rng = np.random.default_rng(14)
    b = simulate(rng, start_ms=0.0, timer_ppm=-25, first_frame=1, lost=(600,))
    clock = fit(b, with_block=False)  # the block index is not in the file: the overrun is invisible
    assert not clock.reliable
    assert any("whole blocks" in w for w in clock.warnings)
    assert clock.rejected > 100


def test_wrong_frame_numbers_are_rejected():
    rng = np.random.default_rng(6)
    a = simulate(rng, start_ms=0.0, timer_ppm=+40, outlier_rate=0.03)
    b = simulate(rng, start_ms=0.0, timer_ppm=-25, outlier_rate=0.03)
    clocks = {"A": fit(a), "B": fit(b)}
    assert clocks["A"].rejected > 0 and clocks["B"].rejected > 0
    assert clocks["A"].reliable and clocks["B"].reliable
    align(clocks)
    assert worst_difference_us(a, b, clocks["A"], clocks["B"], TAPS) < TOLERANCE_US


def test_noisy_sof_capture():
    rng = np.random.default_rng(7)
    a = simulate(rng, start_ms=0.0, timer_ppm=+40, sof_jitter_us=20.0)
    b = simulate(rng, start_ms=0.0, timer_ppm=-25, sof_jitter_us=20.0)
    clocks = {"A": fit(a), "B": fit(b)}
    align(clocks)
    assert clocks["A"].usb_rms_us == pytest.approx(20.0, rel=0.2)
    assert clocks["A"].usb_jitter_us == pytest.approx(20.0, rel=0.2)
    assert worst_difference_us(a, b, clocks["A"], clocks["B"], TAPS) < TOLERANCE_US


def test_a_slow_drift_of_the_host_frame_clock_cancels_in_the_time_differences():
    # Measured on 8 December 2026: in a take of 15 minutes, the SOF residuals of two boards were
    # 92 us rms each, but 0.9 us rms on their difference. The drift is common to the boards.
    rng = np.random.default_rng(11)
    a = simulate(rng, start_ms=0.0, timer_ppm=+40, sof_wander_us=100.0)
    b = simulate(rng, start_ms=0.0, timer_ppm=-25, sof_wander_us=100.0)
    clocks = {"A": fit(a), "B": fit(b)}
    align(clocks)
    assert clocks["A"].usb_rms_us > 30.0 and clocks["B"].usb_rms_us > 30.0
    # The simulated fast jitter is 1 us (the default of `simulate`).
    assert clocks["A"].usb_jitter_us == pytest.approx(1.0, rel=0.3)
    assert clocks["B"].usb_jitter_us == pytest.approx(1.0, rel=0.3)
    assert worst_difference_us(a, b, clocks["A"], clocks["B"], TAPS) < TOLERANCE_US


def test_three_boards():
    rng = np.random.default_rng(8)
    boards = {
        "A": simulate(rng, start_ms=0.0, timer_ppm=+40, first_frame=900),
        "B": simulate(rng, start_ms=1234.5, timer_ppm=-25, first_frame=900),
        "C": simulate(rng, start_ms=77.0, timer_ppm=+3, first_frame=900),
    }
    clocks = {name: fit(board) for name, board in boards.items()}
    align(clocks)
    for other in ("B", "C"):
        assert (
            worst_difference_us(boards["A"], boards[other], clocks["A"], clocks[other], [4000.0, 11000.4])
            < TOLERANCE_US
        )


def test_no_host_time_is_reported():
    rng = np.random.default_rng(9)
    a = simulate(rng, start_ms=0.0, timer_ppm=10)
    b = simulate(rng, start_ms=0.0, timer_ppm=20)
    clocks = {"A": fit(a, with_host_time=False), "B": fit(b, with_host_time=False)}
    assert np.isnan(align(clocks)["B"])


def test_too_few_sync_frames():
    rng = np.random.default_rng(10)
    a = simulate(rng, start_ms=0.0, timer_ppm=10, blocks=5)
    assert fit(a) is None


def test_unwrap_ticks_and_frames():
    ticks = np.array([TICK_WRAP - 100, 50, 300], dtype=np.uint32)
    end_u, _sof_u, lag = unwrap_ticks(ticks, ticks + np.uint32(7))
    assert end_u.tolist() == [TICK_WRAP - 100, TICK_WRAP + 50, TICK_WRAP + 300]
    assert lag.tolist() == [7, 7, 7]
    # Two wraps of the frame counter hidden between two sync frames (4.1 s).
    frames = np.array([10, 2047, (10 + 4100) % FRAME_WRAP])
    sof_ticks = np.array([0, 2037 * TICKS_PER_FRAME, 4100 * TICKS_PER_FRAME])
    assert unwrap_frames(frames, sof_ticks).tolist() == [10, 2047, 4110]


def test_robust_line_ignores_outliers():
    x = np.arange(200, dtype=np.float64)
    y = 5.0 + 3.0 * x + np.random.default_rng(0).normal(0, 0.5, 200)
    y[[10, 50, 51, 120]] += 5000
    a, b, mask = robust_line(x, y)
    assert (a, b) == pytest.approx((5.0, 3.0), abs=0.2)
    assert mask.sum() == 196


def test_delay_samples_recovers_a_fraction_of_a_sample():
    rng = np.random.default_rng(11)
    n = 1024
    spectrum = np.fft.rfft(rng.normal(size=n))
    spectrum[n // 4 :] = 0  # band limited, as the microphone signal
    freqs = np.fft.rfftfreq(n)
    for delay in (0.0, 0.37, -2.5, 11.8):
        reference = np.fft.irfft(spectrum, n)
        other = np.fft.irfft(spectrum * np.exp(-2j * np.pi * freqs * delay), n)
        lag, peak = delay_samples(reference[100:600], other[100:600])
        assert lag == pytest.approx(delay, abs=0.1)
        assert peak > 0.8
