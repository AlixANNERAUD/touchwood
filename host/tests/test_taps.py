"""Windows around the tap onsets."""

import numpy as np

from touchwood.taps import cut_windows, detect_guided_onsets


def test_guided_onset_precedes_a_second_peak_of_the_same_impact():
    audio = np.random.default_rng(42).normal(0, 10, 16000)
    attack = 4096
    wave = np.sin(np.arange(320) * 2 * np.pi * 1400 / 16000)
    audio[attack : attack + len(wave)] += wave * 3000
    late_peak = attack + 544  # A stronger pulse 34 ms after the attack of the same impact.
    audio[late_peak : late_peak + len(wave)] += wave * 4500
    np.testing.assert_allclose(detect_guided_onsets(audio), [attack], atol=32)


def test_guided_onset_requires_audio_before_the_attack():
    audio = np.random.default_rng(42).normal(0, 10, 16000)
    wave = np.sin(np.arange(320) * 2 * np.pi * 1400 / 16000) * 4000
    audio[32 : 32 + len(wave)] += wave
    audio[8192 : 8192 + len(wave)] += wave
    np.testing.assert_allclose(detect_guided_onsets(audio), [8192], atol=32)


def test_a_margin_never_changes_the_set_of_windows():
    x = np.arange(1000)
    onsets = np.array([30, 85, 500, 900, 990])  # 30 and 990: the nominal window does not fit
    plain = cut_windows(x, onsets, length=100, pre=40)
    wide = cut_windows(x, onsets, length=100, pre=40, margin=10)
    assert plain.shape == (3, 100) and wide.shape == (3, 120)
    assert np.array_equal(wide[:, 10:110], plain)


def test_a_margin_past_an_edge_repeats_the_edge_sample():
    x = np.arange(200)
    window = cut_windows(x, np.array([45]), length=100, pre=40, margin=10)[0]
    assert list(window[:7]) == [0, 0, 0, 0, 0, 0, 1]
    assert window[10] == 5
