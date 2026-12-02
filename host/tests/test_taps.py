"""Windows around the tap onsets."""

import numpy as np

from touchwood.taps import cut_windows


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
