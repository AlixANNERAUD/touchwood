"""Tap segmentation: find tap onsets in a continuous recording and cut fixed windows."""

from __future__ import annotations

import numpy as np


def frame_energy(x: np.ndarray, hop: int = 32) -> np.ndarray:
    """Short-time energy per hop (DC removed)."""
    x = x.astype(np.float32) - np.mean(x)
    n = len(x) // hop
    return (x[: n * hop].reshape(n, hop) ** 2).mean(axis=1)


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
