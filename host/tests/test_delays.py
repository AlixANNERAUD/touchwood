"""Delays between two boards from the cross-correlation of their windows."""

import numpy as np
import pytest

from touchwood.delays import METHODS, correlation_delays, crop_to_shared_interval, max_delay_ms, pair_delays

RATE = 16_000


def shifted_pair(rng, taps=20, delay_ms=0.3137, offset_samples=13, length=800):
    """Two windows of the same noise burst. The second board hears it `delay_ms` later and starts later."""
    total = 4000
    frequencies = np.fft.rfftfreq(total, 1 / RATE)
    signal = rng.normal(size=(taps, total))
    # A low-pass burst, like the table: nothing above 2.5 kHz.
    spectrum = np.fft.rfft(signal, axis=1) * (frequencies < 2500)
    first_full = np.fft.irfft(spectrum, total, axis=1)
    second_full = np.fft.irfft(spectrum * np.exp(-2j * np.pi * frequencies * delay_ms / 1000), total, axis=1)
    first = first_full[:, 1000 : 1000 + length]
    second = second_full[:, 1000 + offset_samples : 1000 + offset_samples + length]
    start_first = np.zeros(taps)
    start_second = np.full(taps, offset_samples * 1000.0 / RATE)
    return first, second, start_first, start_second


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("delay_ms", [0.0, 0.3137, -0.8137])
def test_a_known_delay_is_recovered_to_a_fraction_of_a_sample(method, delay_ms):
    first, second, start_first, start_second = shifted_pair(np.random.default_rng(0), delay_ms=delay_ms)
    result = correlation_delays(first, second, start_first, start_second, 3.0, method=method)
    # One sample is 0.0625 ms. The envelope has a coarser peak.
    assert np.abs(result.delay_ms - delay_ms).max() < 0.01
    assert not result.ambiguous().any()


def test_the_search_stays_inside_the_physical_bound():
    first, second, start_first, start_second = shifted_pair(np.random.default_rng(1), delay_ms=1.0)
    result = correlation_delays(first, second, start_first, start_second, 0.5, method="xcorr")
    assert np.all(np.abs(result.delay_ms) <= 0.5 + 1e-9)


def test_taps_without_a_shared_clock_have_no_delay():
    first, second, start_first, start_second = shifted_pair(np.random.default_rng(2), taps=6)
    start_second[[1, 4]] = np.nan
    result = correlation_delays(first, second, start_first, start_second, 3.0)
    assert np.isnan(result.delay_ms[[1, 4]]).all()
    assert np.isfinite(result.delay_ms[[0, 2, 3, 5]]).all()


def test_a_crop_gives_the_same_delay_from_a_short_interval():
    first, second, start_first, start_second = shifted_pair(np.random.default_rng(3))
    result = correlation_delays(first, second, start_first, start_second, 3.0, method="xcorr", crop=(1.0, 20.0))
    assert np.abs(result.delay_ms - 0.3137).max() < 0.02


def test_the_crop_cuts_the_same_interval_of_the_shared_clock():
    first = np.tile(np.arange(800.0), (3, 1))
    second = np.tile(np.arange(800.0), (3, 1))
    start_first = np.zeros(3)
    start_second = np.full(3, 4.0)  # the second window starts 64 samples later
    a, b, sa, sb = crop_to_shared_interval(first, second, start_first, start_second, (1.0, 5.0), 80)
    assert a.shape == b.shape == (3, 80)
    # The first sample of each crop is at the same time, to half a sample.
    assert np.abs(sa - sb).max() <= 0.5 * 1000 / RATE + 1e-9
    assert sa[0] == pytest.approx(a[0, 0] * 1000 / RATE)
    assert sb[0] == pytest.approx(4.0 + b[0, 0] * 1000 / RATE)


def test_the_pair_bound_uses_the_board_positions():
    # A (30, 70) and B (140, 60) are 110.45 cm apart.
    assert max_delay_ms("A", "B", speed=300.0) == pytest.approx(1.1045 / 300.0 * 1000.0, rel=1e-3)
    assert max_delay_ms("A", "Z", speed=300.0) == pytest.approx(1.79 / 300.0 * 1000.0)


def test_every_pair_of_boards_gets_a_result():
    first, second, start_first, start_second = shifted_pair(np.random.default_rng(4), taps=4)
    windows = {"A": first, "B": second, "C": second}
    starts = {"A": start_first, "B": start_second, "C": start_second}
    result = pair_delays(windows, starts, ("A", "B", "C"), method="xcorr")
    assert list(result) == [("A", "B"), ("A", "C"), ("B", "C")]
    assert np.abs(result[("B", "C")].delay_ms).max() < 0.01
