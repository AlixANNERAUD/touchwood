"""Delay between two boards from the cross-correlation of their tap windows.

The onset detector gives the arrival time of a tap with an error of about one sample (62.5 us at
16 kHz). Two boards that share one clock (USB start-of-frame synchronisation, `touchwood.sync`)
allow a finer measurement: the delay that best aligns the two waveforms.

The delay of board `b` against board `a` is the time of arrival at `b` minus the time of arrival at
`a`, in milliseconds. It is the difference of the window start times on the shared clock plus the lag
of the cross-correlation peak:

    delay = (start_b - start_a) + lag / rate

where `start_a` and `start_b` are the shared times of the first sample of each window (`ws_<board>`
of `touchwood.dataset`) and `lag` is positive when `b` is later.

Three correlators are available (`METHODS`):

- `phat`: generalised cross-correlation with phase transform. The cross-spectrum keeps only its phase, so
  every frequency of the band counts the same and the peak is narrow.
- `xcorr`: plain cross-correlation of the band-limited windows.
- `envelope`: cross-correlation of the envelopes (magnitude of the analytic signal) of the band-limited
  windows. It measures the group delay.

The features use no label, so the delays can be computed once for the whole dataset before the
cross-validation.

Result: these delays are not better than the onset delays, and the sweep does not use them. The
measurement is `scripts/delay_quality.py` on session 20261208_table1_s2 (1498 knuckle taps of the
continuous takes, 4 boards, mean over the 6 board pairs):

    delay                          robust within   ratio   corr   gross
    onset (refined onsets)             0.076 ms     10.7    0.91    1.6 %
    best correlation (xcorr, crop)     0.143 ms      7.5    0.60   31 %
    phat (worst)                       0.484 ms      2.3    0.56   41 %

"Robust within" is the spread of the delay over the taps of one point (median absolute deviation).
"Ratio" is the spread between points divided by that spread. "Corr" is the correlation with the
difference of the distances to the two boards. "Gross" is the share of taps more than 0.5 ms from
the median of their point. The reasons:

- The table is a dispersive plate. The waveforms at two distances are not shifted copies of each
  other, so the correlation has several close peaks. About 40 % of the taps have a second peak that
  is at least 0.8 of the first one.
- The microphone signal has almost no energy above 2 kHz (99.5 % of the power is below it). The
  phase transform gives the same weight to every bin, so it amplifies the empty bins. It is the
  worst method.
- A search limited to 0.15 ms around the onset delay removes the ambiguity but gives 0.105 ms robust
  spread. The onset delays give 0.091 ms on the same taps (all 1665 knuckle taps, exploratory run).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.signal import windows as signal_windows

AUDIO_RATE_HZ = 16_000
METHODS = ("phat", "xcorr", "envelope")
BAND_HZ = (300.0, 7000.0)
TABLE_DIAGONAL_M = 1.79  # sqrt(1.6^2 + 0.8^2), the bound for a board without a known position
LOW_WAVE_SPEED_M_PER_S = 300.0  # the search accepts delays down to this wave speed
INTERPOLATION = 8  # the correlation is computed on a grid 8 times finer than the samples
AMBIGUOUS_RATIO = 0.8  # a second peak above this share of the first peak makes the delay ambiguous
PEAK_EXCLUSION_SAMPLES = 3.0  # the second peak is at least this far from the first one
PHAT_FLOOR = 1e-3  # share of the largest cross-spectrum magnitude below which PHAT stops amplifying
TAPER_ALPHA = 0.1  # the Tukey taper acts on 5 percent of the window at each end only
CHUNK = 128  # taps per block of the computation, to bound the memory

# Board positions in cm from the far left corner of the table. They must match the table of board
# positions in host/DATASET.md (section 2). That table is prose: no code module holds the positions
# in one place (`scripts/board_layout.py` and `scripts/label_sequence.py` take their own). Change
# these values when the table changes. A, B and C keep their place in every session. D exists from
# the second session.
BOARD_POSITIONS_CM = {"A": (30.0, 70.0), "B": (140.0, 60.0), "C": (50.0, 10.0), "D": (110.0, 10.0)}


@dataclass(frozen=True)
class Delays:
    """Result of `correlation_delays` for N taps."""

    delay_ms: np.ndarray  # (N,) delay of the second board against the first one; NaN if not measurable
    peak: np.ndarray  # (N,) normalised correlation at the peak (1 for a perfect match)
    second_ratio: np.ndarray  # (N,) second peak divided by the first peak; 0 if there is no second peak

    def ambiguous(self, ratio: float = AMBIGUOUS_RATIO) -> np.ndarray:
        """True where a second peak comes close to the first one."""
        return self.second_ratio >= ratio


def max_delay_ms(
    first: str,
    second: str,
    speed: float = LOW_WAVE_SPEED_M_PER_S,
    positions: dict[str, tuple[float, float]] | None = None,
) -> float:
    """Largest possible delay between two boards, in milliseconds.

    The arrival times at two boards differ by at most the distance between them divided by the wave
    speed. A board without a known position gets the table diagonal. `speed` is the lowest wave speed
    that the search accepts, in m/s.
    """
    positions = BOARD_POSITIONS_CM if positions is None else positions
    if first in positions and second in positions:
        (x1, y1), (x2, y2) = positions[first], positions[second]
        distance = float(np.hypot(x1 - x2, y1 - y2)) / 100.0
    else:
        distance = TABLE_DIAGONAL_M
    return distance / speed * 1000.0


def _spectra(windows: np.ndarray, band: tuple[float, float] | None, rate: float, size: int):
    """Spectra (rfft of `size` points) of mean-free tapered windows, and the mask of the bins in the band."""
    x = np.asarray(windows, dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    x = x * signal_windows.tukey(x.shape[1], TAPER_ALPHA)
    spectra = np.fft.rfft(x, size, axis=1)
    frequencies = np.fft.rfftfreq(size, 1.0 / rate)
    inside = (frequencies > 0) if band is None else (frequencies >= band[0]) & (frequencies <= band[1])
    return spectra * inside, inside


def _envelope_spectra(spectra: np.ndarray, length: int, size: int) -> np.ndarray:
    """Spectra of the mean-free envelopes of windows that are given as one-sided spectra."""
    analytic = np.zeros((spectra.shape[0], size), dtype=np.complex128)
    analytic[:, : spectra.shape[1]] = 2.0 * spectra
    envelope = np.abs(np.fft.ifft(analytic, axis=1))[:, :length]
    envelope = envelope - envelope.mean(axis=1, keepdims=True)
    return np.fft.rfft(envelope, size, axis=1)


def _energy(spectra: np.ndarray, size: int) -> np.ndarray:
    """Energy of the signals from their one-sided spectra (Parseval)."""
    return 2.0 * (np.abs(spectra) ** 2).sum(axis=1) / size


def _delays_block(first, second, start_first, start_second, max_delay, method, band, rate, interpolation):
    length = first.shape[1]
    size = 1 << (2 * length - 1).bit_length()  # a power of two above 2 * length: the correlation does not wrap
    spectrum_first, inside = _spectra(first, band, rate, size)
    spectrum_second, _ = _spectra(second, band, rate, size)
    if method == "envelope":
        spectrum_first = _envelope_spectra(spectrum_first, length, size)
        spectrum_second = _envelope_spectra(spectrum_second, length, size)
    cross = np.conj(spectrum_first) * spectrum_second
    if method == "phat":
        magnitude = np.abs(cross)
        floor = PHAT_FLOOR * magnitude.max(axis=1, keepdims=True) + 1e-30
        cross = np.where(inside, cross / np.maximum(magnitude, floor), 0.0)
        norm = np.full(len(first), 2.0 * inside.sum() / size)
    else:
        norm = np.sqrt(_energy(spectrum_first, size) * _energy(spectrum_second, size))
    correlation = np.fft.irfft(cross, size * interpolation, axis=1) * interpolation
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = correlation / norm[:, None]
    total = correlation.shape[1]
    lags = np.fft.fftfreq(total, 1.0 / total) / interpolation  # in samples, from -size/2 to size/2
    shift = start_second - start_first  # the delay in milliseconds when the lag is 0
    grid = shift[:, None] + lags[None, :] / rate * 1000.0
    valid = np.abs(grid) <= max_delay[:, None]
    masked = np.where(valid, correlation, -np.inf)
    best = masked.argmax(axis=1)
    rows = np.arange(len(first))
    peak = correlation[rows, best]
    left, right = correlation[rows, (best - 1) % total], correlation[rows, (best + 1) % total]
    denominator = left - 2 * peak + right
    with np.errstate(invalid="ignore", divide="ignore"):
        offset = np.where(denominator < 0, 0.5 * (left - right) / denominator, 0.0)
    offset = np.clip(offset, -1.0, 1.0)
    # A peak at the edge of the range must not leave it after the refinement.
    delay = np.clip(shift + (lags[best] + offset / interpolation) / rate * 1000.0, -max_delay, max_delay)
    local = (correlation >= np.roll(correlation, 1, axis=1)) & (correlation >= np.roll(correlation, -1, axis=1))
    far = np.abs(lags[None, :] - lags[best][:, None]) >= PEAK_EXCLUSION_SAMPLES
    second_peak = np.where(valid & local & far, correlation, -np.inf).max(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(np.isfinite(second_peak) & (peak > 0), np.maximum(second_peak, 0.0) / peak, 0.0)
    measurable = np.isfinite(shift) & valid.any(axis=1) & np.isfinite(peak)
    return (
        np.where(measurable, delay, np.nan),
        np.where(measurable, peak, np.nan),
        np.where(measurable, ratio, np.nan),
    )


def crop_to_shared_interval(
    first: np.ndarray,
    second: np.ndarray,
    start_first: np.ndarray,
    start_second: np.ndarray,
    crop: tuple[float, float],
    onset_sample: int,
    rate: float = AUDIO_RATE_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut the same interval of the shared clock from the windows of two boards.

    The windows of a tap start at the onset that each board detected, so the two windows can start
    some milliseconds apart (the detector can be wrong by 2 ms). The interval starts `crop[0]`
    milliseconds before the earlier of the two onsets and lasts `crop[1]` milliseconds.
    `onset_sample` is the index of the onset in a window. Each window is cut at the nearest sample, so the
    two crops differ by at most half a sample: the returned start times hold the exact start of each
    crop. An interval that does not fit in a window moves to fit. Returns the two crops and their start times.
    """
    count, length = first.shape
    lead, span = crop
    size = round(span * rate / 1000.0)
    if size < 2 or size > length:
        raise ValueError(f"the crop of {span} ms does not fit in a window of {length} samples")
    onset = np.minimum(start_first, start_second) + onset_sample * 1000.0 / rate
    begin = onset - lead
    rows = np.arange(count)[:, None]
    columns = np.arange(size)[None, :]
    crops, starts = [], []
    for windows, start in ((first, start_first), (second, start_second)):
        with np.errstate(invalid="ignore"):
            index = np.rint((begin - start) * rate / 1000.0)
        index = np.clip(np.where(np.isfinite(index), index, 0), 0, length - size).astype(int)
        crops.append(windows[rows, index[:, None] + columns])
        starts.append(start + index * 1000.0 / rate)
    return crops[0], crops[1], starts[0], starts[1]


def correlation_delays(
    first: np.ndarray,
    second: np.ndarray,
    start_first: np.ndarray,
    start_second: np.ndarray,
    max_delay: float | np.ndarray,
    *,
    method: str = "phat",
    band: tuple[float, float] | None = BAND_HZ,
    crop: tuple[float, float] | None = None,
    onset_sample: int = 80,
    rate: float = AUDIO_RATE_HZ,
    interpolation: int = INTERPOLATION,
) -> Delays:
    """Delay of `second` against `first` for each tap, from the windows of two boards.

    `first` and `second` have shape (taps, samples). `start_first` and `start_second` are the shared
    times of the first sample of each window, in milliseconds (NaN where the boards have no shared
    clock: the delay is then NaN). The search covers the delays with an absolute value up to
    `max_delay` milliseconds (see `max_delay_ms`), so a peak outside the physical range is never
    chosen. The peak is refined by a parabola through the three points around it. With
    `interpolation` above 1, the correlation is first computed on a grid that many times finer than
    the samples (zero padding of the spectrum), so that the parabola sits on a smooth peak.

    The band limits the spectrum for all methods. `method` is one of `METHODS`. With `crop` =
    (lead, span) in milliseconds, only that interval is correlated (see `crop_to_shared_interval`,
    `onset_sample` is the index of the onset in a window): the ringing of the table after the first
    arrivals hides the delay otherwise.
    """
    if method not in METHODS:
        raise ValueError(f"unknown delay method {method!r}")
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("the two windows of a tap must have the same length")
    count = len(first)
    start_first = np.array(np.broadcast_to(np.asarray(start_first, dtype=np.float64), (count,)))
    start_second = np.array(np.broadcast_to(np.asarray(start_second, dtype=np.float64), (count,)))
    max_delay = np.broadcast_to(np.asarray(max_delay, dtype=np.float64), (count,))
    if crop is not None and count:
        first, second, start_first, start_second = crop_to_shared_interval(
            first, second, start_first, start_second, crop, onset_sample, rate
        )
    blocks = [
        _delays_block(
            first[i : i + CHUNK],
            second[i : i + CHUNK],
            start_first[i : i + CHUNK],
            start_second[i : i + CHUNK],
            max_delay[i : i + CHUNK],
            method,
            band,
            rate,
            interpolation,
        )
        for i in range(0, count, CHUNK)
    ]
    if not blocks:
        empty = np.empty(0)
        return Delays(empty, empty, empty)
    return Delays(*(np.concatenate(column) for column in zip(*blocks)))


def pair_delays(
    windows: dict[str, np.ndarray],
    starts: dict[str, np.ndarray],
    boards: tuple[str, ...],
    *,
    method: str = "phat",
    band: tuple[float, float] | None = BAND_HZ,
    speed: float = LOW_WAVE_SPEED_M_PER_S,
    positions: dict[str, tuple[float, float]] | None = None,
) -> dict[tuple[str, str], Delays]:
    """`correlation_delays` for every pair of `boards`, in the order of `itertools.combinations`."""
    return {
        (a, b): correlation_delays(
            windows[a], windows[b], starts[a], starts[b], max_delay_ms(a, b, speed, positions), method=method, band=band
        )
        for a, b in itertools.combinations(boards, 2)
    }
