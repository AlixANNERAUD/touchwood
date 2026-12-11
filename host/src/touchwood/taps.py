"""Tap segmentation: find tap onsets in a continuous recording and cut fixed windows."""

from __future__ import annotations

import re

import numpy as np
from scipy.signal import butter, find_peaks, sosfilt, sosfiltfilt

GUIDED_HIGH_PASS_HZ = 300  # The table rings below 200 Hz.
GUIDED_IMPACT_DB = 35.0  # The high-pass peak must stand above the background noise.
GUIDED_MIN_SPACING_S = 0.15  # Merge closely spaced peaks from the same impact.
GUIDED_RINGING_S = 0.5  # Reject weaker peaks while the table rings after a tap.
GUIDED_ONSET_SEARCH_S = 0.5  # Limit onset search because the table rings for about 0.5 s.
GUIDED_RINGING_DROP_DB = 18.0  # Reject much weaker peaks during the decay of a detected impact.
GUIDED_BROADBAND_RISE_DB = 15.0  # Use a lower threshold for the onset after confirming a high-pass impact.
GUIDED_IMPACT_QUIET_S = 0.02  # Brief dips in both bands can occur within one impact.
TAP_PRE_SECONDS = 0.005  # The dataset window includes audio before the attack.
PICK_HIGH_PASS_HZ = 300  # The table rings below 200 Hz.
PICK_NOISE_FACTOR = 8.0
PICK_PEAK_FRACTION = 0.05
PICK_HALF_WINDOW = 240  # samples (15 ms) on each side of the centre
PICK_NOISE = 560  # samples (35 ms) of noise before the search window
PICK_MAIN = 48  # samples (3 ms) after the crossing, to reach 30 % of the peak
GUIDED_POINT_LABEL = re.compile(r"p\d+_\d+")
CONFIDENCE_LEVELS = ("low", "medium", "high")


def confidence_mask(confidence: np.ndarray, minimum: str) -> np.ndarray:
    """Keep ungraded taps and all grades at or above the minimum."""
    return np.isin(confidence, (*CONFIDENCE_LEVELS[CONFIDENCE_LEVELS.index(minimum) :], "ungraded"))


def frame_power(x: np.ndarray, hop: int = 32) -> np.ndarray:
    """Mean square of each frame of `hop` samples."""
    n = len(x) // hop
    return (x[: n * hop].reshape(n, hop) ** 2).mean(axis=1)


def frame_energy(x: np.ndarray, hop: int = 32) -> np.ndarray:
    """Short-time energy per hop (DC removed)."""
    return frame_power(x.astype(np.float32) - np.mean(x), hop)


def detect_onsets(
    x: np.ndarray,
    fs: int = 16_000,
    hop: int = 32,
    threshold_db: float = 15.0,
    refractory_s: float = 0.25,
) -> np.ndarray:
    """Sample indices where the energy rises `threshold_db` above the median noise floor.

    Same idea as the planned on-device trigger: cheap, always-on, energy-based.
    """
    e_db = 10 * np.log10(frame_energy(x, hop) + 1e-9)
    floor = np.median(e_db)
    above = e_db > floor + threshold_db
    onsets, last = [], -np.inf
    for i in np.flatnonzero(above & ~np.r_[False, above[:-1]]):
        t = i * hop
        if t - last >= refractory_s * fs:
            onsets.append(t)
            last = t
    return np.asarray(onsets, dtype=int)


def detect_guided_onsets(x: np.ndarray, fs: int = 16_000, hop: int = 32) -> np.ndarray:
    """Find impacts in one guided recording and suppress the table's ringing."""
    if len(x) < hop * 3:
        return np.empty(0, dtype=int)
    high_pass = butter(4, GUIDED_HIGH_PASS_HZ, "highpass", fs=fs, output="sos")
    energy = 10 * np.log10(frame_energy(sosfiltfilt(high_pass, x), hop) + 1e-9)
    floor = np.median(energy)
    peaks, _ = find_peaks(energy, height=floor + GUIDED_IMPACT_DB, distance=max(1, GUIDED_MIN_SPACING_S * fs / hop))
    impact = energy >= floor + GUIDED_IMPACT_DB
    impact_rises = np.flatnonzero(impact & ~np.r_[False, impact[:-1]])
    broadband = 10 * np.log10(frame_energy(x, hop) + 1e-9)
    above = broadband > np.median(broadband) + GUIDED_BROADBAND_RISE_DB
    rises = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    active = np.flatnonzero(above | (energy >= floor + GUIDED_IMPACT_DB))
    starts = active[np.r_[True, np.diff(active) * hop > GUIDED_IMPACT_QUIET_S * fs]] if len(active) else active
    onsets = []
    previous = None
    for peak in peaks:
        if (
            previous is not None
            and (peak - previous) * hop < GUIDED_RINGING_S * fs
            and energy[peak] < energy[previous] - GUIDED_RINGING_DROP_DB
        ):
            continue
        # Find the first broadband rise in the same activity, even if a later peak is stronger.
        start = starts[np.searchsorted(starts, peak, side="right") - 1]
        search_start = max(start, peak - round(GUIDED_ONSET_SEARCH_S * fs / hop))
        # Keep the accepted peak's high-pass onset if no broadband rise is inside the search window.
        peak_rise = np.searchsorted(impact_rises, peak, side="right") - 1
        frame = impact_rises[peak_rise] if peak_rise >= 0 else peak
        rise = np.searchsorted(rises, search_start)
        if onsets:
            rise = max(rise, np.searchsorted(rises, onsets[-1] // hop, side="right"))
        if rise < len(rises) and rises[rise] <= peak:
            frame = rises[rise]
        sample = frame * hop
        if start * hop >= round(TAP_PRE_SECONDS * fs) and (not onsets or sample > onsets[-1]):
            onsets.append(sample)
        previous = peak
    return np.asarray(onsets, dtype=int)


def causal_high_pass(x: np.ndarray, fs: int = 16_000) -> np.ndarray:
    """High-pass `x` with the causal filter that `pick_onset` needs.

    A zero-phase filter moves part of the attack before the onset.
    """
    return sosfilt(butter(2, PICK_HIGH_PASS_HZ, "highpass", fs=fs, output="sos"), x)


def pick_onset(
    causal: np.ndarray,
    center: float,
    half_window: int = PICK_HALF_WINDOW,
    noise_factor: float = PICK_NOISE_FACTOR,
) -> float:
    """Onset (fractional sample) within `half_window` samples of sample `center`.

    `causal` is the output of `causal_high_pass`. The noise is the `PICK_NOISE` samples before the
    search window. The threshold is the larger of `noise_factor` noise deviations and
    `PICK_PEAK_FRACTION` of the peak. The onset is the first crossing that reaches 30 % of the peak
    within `PICK_MAIN` samples. Linear interpolation gives the sub-sample position.
    Returns NaN if the windows go past an edge of the signal or if there is no crossing.
    """
    c = round(center)
    lo = c - half_window
    if lo - PICK_NOISE < 0 or c + half_window + PICK_MAIN > len(causal):
        return float("nan")
    noise = causal[lo - PICK_NOISE : lo]
    mu, sd = noise.mean(), noise.std() + 1e-9
    w = np.abs(causal[lo : c + half_window + PICK_MAIN] - mu)
    peak = w[: 2 * half_window].max()
    threshold = max(noise_factor * sd, PICK_PEAK_FRACTION * peak)
    # The first crossing followed within 3 ms by 30 % of the peak: a weak contact before
    # the tap does not reach this level and is skipped.
    for i in np.flatnonzero(w[: 2 * half_window] > threshold):
        if i > 0 and w[i : i + PICK_MAIN].max() >= 0.3 * peak:
            a0, a1 = w[i - 1], w[i]
            return float(lo + i - 1 + (threshold - a0) / (a1 - a0))
    return float("nan")


def cut_windows(x: np.ndarray, onsets: np.ndarray, length: int = 800, pre: int = 80, margin: int = 0) -> np.ndarray:
    """Windows of `length` samples starting `pre` samples before each onset, plus `margin` samples on each side.

    The returned length is `length + 2 * margin`. An onset whose nominal window (without the margin)
    does not fit in `x` is skipped, so the margin never changes the set of windows. A margin that
    goes past an edge of `x` repeats the edge sample.
    """
    total = length + 2 * margin
    start_pre = pre + margin
    out = []
    for onset in onsets:
        start = int(onset) - start_pre
        stop = start + total
        if start + margin < 0 or start + margin + length > len(x):
            continue
        left, right = max(0, -start), max(0, stop - len(x))
        window = x[max(0, start) : min(len(x), stop)]
        out.append(np.pad(window, [(left, right)] + [(0, 0)] * (x.ndim - 1), mode="edge"))
    return np.stack(out) if out else np.empty((0, total), dtype=x.dtype)


def pair_onsets(a: np.ndarray, b: np.ndarray, fs: int = 16_000, tol_s: float = 0.03) -> np.ndarray:
    """Match the same taps seen by two boards recorded at the same time on separate ports.

    The two recordings start at slightly different times, so their onsets differ by an unknown
    offset. Taps are irregular, so the offset that lines up the most onsets is the right one:
    try every pairwise difference, keep the one with the most matches within `tol_s`.
    Returns an (n, 2) array of matched onset indices (a, b).
    """
    if len(a) == 0 or len(b) == 0:
        return np.empty((0, 2), dtype=int)
    tol = tol_s * fs
    # Each onset in ``a`` contributes a union of offset intervals where a
    # board-b onset is within tolerance. Sweep their interval endpoints once.
    # This keeps the result exact when intervals overlap and avoids a distance
    # matrix for every candidate offset.
    starts, ends = [], []
    for onset in a:
        left = np.ceil(b - onset - tol).astype(int)
        right = np.floor(b - onset + tol).astype(int)
        merged_start, merged_end = int(left[0]), int(right[0])
        for start, end in zip(left[1:], right[1:]):
            start, end = int(start), int(end)
            if start <= merged_end + 1:
                merged_end = max(merged_end, end)
            else:
                starts.append(merged_start)
                ends.append(merged_end + 1)
                merged_start, merged_end = start, end
        starts.append(merged_start)
        ends.append(merged_end + 1)
    events = np.concatenate((np.asarray(starts), np.asarray(ends)))
    changes = np.concatenate((np.ones(len(starts), dtype=int), -np.ones(len(ends), dtype=int)))
    order = np.argsort(events, kind="stable")
    events, changes = events[order], changes[order]
    candidates = np.unique((b[None, :] - a[:, None]).ravel())
    counts = np.cumsum(changes)
    positions = np.searchsorted(events, candidates, side="right") - 1
    hits = np.where(positions >= 0, counts[np.maximum(positions, 0)], 0)
    best = int(np.max(hits))
    best_offset = int(candidates[np.flatnonzero(hits == best)[0]])
    pairs = []
    for i in a:
        j = np.argmin(np.abs(b - (i + best_offset)))
        if abs(b[j] - (i + best_offset)) <= tol:
            pairs.append((i, b[j]))
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def match_onsets(onsets: dict[str, np.ndarray], fs: int = 16_000, tol_s: float = 0.03) -> dict[str, np.ndarray]:
    """Match the same taps across any number of boards recorded at the same time.

    The first board is the reference: every other board is paired with it by `pair_onsets`.
    A tap is kept only if every board heard it. Returns, for each board, the onset indices of
    the kept taps, in the same order for all boards. With one board, returns its onsets.
    """
    boards = list(onsets)
    ref = boards[0]
    if len(boards) == 1:
        return {ref: np.asarray(onsets[ref], dtype=int)}
    matched = {}
    for b in boards[1:]:
        pairs = pair_onsets(onsets[ref], onsets[b], fs, tol_s)
        matched[b] = {int(i): int(j) for i, j in pairs}
    common = sorted(set.intersection(*(set(m) for m in matched.values())))
    out = {ref: np.asarray(common, dtype=int)}
    for b in boards[1:]:
        out[b] = np.asarray([matched[b][i] for i in common], dtype=int)
    return out
