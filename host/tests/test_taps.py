"""Windows around the tap onsets."""

import numpy as np

from touchwood.dataset import refine_onsets
from touchwood.taps import causal_high_pass, cut_windows, detect_guided_onsets, pick_onset


def noise_with_attack(attack: int, length: int = 4096) -> np.ndarray:
    audio = np.random.default_rng(42).normal(0, 10, length)
    audio[attack : attack + 320] += 4000 * np.sin(np.arange(1, 321) * 2 * np.pi * 1400 / 16000)
    return audio


def test_pick_onset_finds_the_attack_from_a_coarse_centre():
    causal = causal_high_pass(noise_with_attack(2000))
    for center in (1900, 2000, 2100):
        np.testing.assert_allclose(pick_onset(causal, center), 2000, atol=1)


def test_pick_onset_returns_nan_at_an_edge_or_without_a_crossing():
    causal = causal_high_pass(noise_with_attack(2000))
    assert np.isnan(pick_onset(causal, 700))  # The noise window starts before the signal.
    assert np.isnan(pick_onset(causal, len(causal) - 100))  # The search window ends after the signal.
    assert np.isnan(pick_onset(causal, 3500))  # The window contains no attack.


def test_refine_onsets_keeps_and_marks_the_coarse_onsets_without_a_pick():
    onsets, missed = refine_onsets(noise_with_attack(2000), np.array([1984, 3500]))
    np.testing.assert_allclose(onsets, [2000, 3500], atol=1)
    assert missed.tolist() == [False, True]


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


def test_guided_onset_search_does_not_reach_far_back_into_continuous_noise():
    sample_rate = 16_000
    audio = np.random.default_rng(42).normal(0, 10, sample_rate * 3)
    audio[int(0.2 * sample_rate) : int(1.2 * sample_rate)] += np.random.default_rng(43).normal(0, 120, int(sample_rate))
    attack = sample_rate
    wave = np.sin(np.arange(320) * 2 * np.pi * 1400 / sample_rate) * 4000
    audio[attack : attack + len(wave)] += wave
    onset = detect_guided_onsets(audio)[0]
    np.testing.assert_allclose(onset, attack, atol=32)


def test_guided_onsets_keep_two_taps_0_4_seconds_apart_over_ringing():
    sample_rate = 16_000
    audio = np.random.default_rng(42).normal(0, 10, sample_rate * 2)
    wave = np.sin(np.arange(320) * 2 * np.pi * 1400 / sample_rate)
    first, second = 4096, 4096 + int(0.4 * sample_rate)
    ringing_time = np.arange(second - first + 320) / sample_rate
    audio[first : second + 320] += 5000 * np.sin(2 * np.pi * 110 * ringing_time) * np.exp(-ringing_time / 0.15)
    audio[first : first + len(wave)] += wave * 3000
    audio[second : second + len(wave)] += wave * 5000
    onsets = detect_guided_onsets(audio)
    np.testing.assert_allclose(onsets, [first, second], atol=32)


def test_guided_onset_ignores_activity_cut_off_at_take_start():
    sample_rate = 16_000
    time = np.arange(sample_rate) / sample_rate
    audio = (500 * np.sin(2 * np.pi * 100 * time)).astype(float)
    wave = np.sin(np.arange(320) * 2 * np.pi * 1400 / sample_rate)
    audio[:128] += wave[:128] * 500
    audio[128 : 128 + len(wave)] += wave * 4000
    complete_tap = 8192
    audio[complete_tap : complete_tap + len(wave)] += wave * 4000
    onsets = detect_guided_onsets(audio)
    assert not np.any(np.abs(onsets - 128) <= 32)
    np.testing.assert_allclose(onsets, [complete_tap], atol=32)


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
