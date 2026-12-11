"""Prepare tap windows and calculate handcrafted features.

Each function takes the windows of one board and returns a matrix with one row per tap. The
features do not use the labels, so they can be computed once for the whole dataset before the
cross-validation: they cannot leak information from a test fold.

Audio window (see `touchwood.dataset`): `AUDIO_LEN` samples at `AUDIO_RATE_HZ`, which start `PRE` samples
before the onset. IMU window: `IMU_LEN` samples of 6 axes (3 accelerometer, 3 gyroscope).
"""

from __future__ import annotations

import itertools

import numpy as np

AUDIO_RATE_HZ = 16_000
AUDIO_LEN = 800  # 50 ms at 16 kHz
IMU_LEN = 100
IMU_AXES = 6
LOGE_SCALE = 4.5  # Maps the log peak of a signed 16-bit window to about [0, 1].
AUDIO_BANDS = 16  # number of log-spaced frequency bands
AUDIO_LOW_HZ = 100.0
AUDIO_HIGH_HZ = 8000.0
AUDIO_FEATURES = AUDIO_BANDS + 10
IMU_RATE_HZ = 952.0  # nominal sampling rate of the IMU
IMU_BAND_EDGES_HZ = (2.0, 20.0, 50.0, 100.0, 200.0, 470.0)
IMU_FEATURES = IMU_AXES * (2 + len(IMU_BAND_EDGES_HZ) - 1)
EPSILON = 1e-9
TIME_DIFFERENCE_NORMALISATIONS = ("none", "per-tap", "both")


def prepare(raw: dict, boards: tuple[str, ...], use_imu: bool, imu_scale: float = 1.0) -> dict:
    """Raw dataset -> model inputs. The firmware must apply exactly the same transform.

    - Audio is normalised **per board** by its own peak, so each board can run its encoder alone
      (split computing). The peak itself is kept as a separate log-energy feature (`loge_b`):
      the head sees the energy *ratio* between boards, which a shared normalisation would
      otherwise need both boards' raw data to compute.
    - IMU keeps its physical scale (one global constant), since amplitude carries information.
    """
    if use_imu:
        for board in boards:
            if f"imu_{board}" in raw and not np.isfinite(raw[f"imu_{board}"]).all():
                raise ValueError(f"imu_{board} contains a non-finite window; filter invalid taps before prepare")
        if "imu_valid" in raw and not np.asarray(raw["imu_valid"], dtype=bool).all():
            raise ValueError("raw data contains invalid IMU taps; filter them before prepare")
    inputs = {}
    for b in boards:
        a = raw[f"audio_{b}"].astype(np.float32)
        a = a - a.mean(axis=1, keepdims=True)
        peak = np.abs(a).max(axis=1, keepdims=True) + 1e-6
        inputs[f"audio_{b}"] = (a / peak)[:, None, :, None]
        inputs[f"loge_{b}"] = (np.log10(peak + 1.0) / LOGE_SCALE).astype(np.float32)
        if use_imu and f"imu_{b}" in raw:
            inputs[f"imu_{b}"] = (raw[f"imu_{b}"].astype(np.float32) / imu_scale)[:, None, :, :]
    return inputs


def _band_energies(power: np.ndarray, frequencies: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Sum of the power spectrum in each band `[edges[i], edges[i + 1])`. Shape (..., bands)."""
    columns = []
    for low, high in itertools.pairwise(edges):
        mask = (frequencies >= low) & (frequencies < high)
        columns.append(power[..., mask].sum(axis=-1))
    return np.stack(columns, axis=-1)


def audio_features(windows: np.ndarray, rate: float = AUDIO_RATE_HZ) -> np.ndarray:
    """Band energies, spectral shape and envelope of microphone windows.

    Columns (`AUDIO_FEATURES` in total):
    - `AUDIO_BANDS` log10 band energies, each minus the log10 of the total energy (spectral shape);
    - log10 of the peak and of the RMS value (the level, which the other boards can compare with);
    - spectral centroid, spread, roll-off at 85 percent, flatness and dominant frequency;
    - time of the peak and decay time from the peak to 10 percent of it, in milliseconds;
    - zero-crossing rate.
    """
    x = np.asarray(windows, dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    length = x.shape[1]
    peak = np.abs(x).max(axis=1) + 1.0
    rms = np.sqrt((x**2).mean(axis=1)) + 1.0
    power = np.abs(np.fft.rfft(x * np.hanning(length), axis=1)) ** 2
    frequencies = np.fft.rfftfreq(length, 1.0 / rate)
    edges = np.geomspace(AUDIO_LOW_HZ, AUDIO_HIGH_HZ, AUDIO_BANDS + 1)
    bands = _band_energies(power, frequencies, edges)
    total = power.sum(axis=1) + EPSILON
    shape = np.log10(bands + EPSILON) - np.log10(total)[:, None]
    usable = (frequencies >= AUDIO_LOW_HZ) & (frequencies <= AUDIO_HIGH_HZ)
    p, f = power[:, usable] + EPSILON, frequencies[usable]
    weight = p / p.sum(axis=1, keepdims=True)
    centroid = weight @ f
    spread = np.sqrt(np.maximum(weight @ (f**2) - centroid**2, 0.0))
    rolloff = f[np.argmax(np.cumsum(weight, axis=1) >= 0.85, axis=1)]
    flatness = np.exp(np.log(p).mean(axis=1)) / p.mean(axis=1)
    dominant = f[np.argmax(p, axis=1)]
    magnitude = np.abs(x)
    peak_index = magnitude.argmax(axis=1)
    after = np.arange(length)[None, :] >= peak_index[:, None]
    below = after & (magnitude < 0.1 * magnitude.max(axis=1, keepdims=True))
    decay_index = np.where(below.any(axis=1), below.argmax(axis=1), length)
    crossings = (np.diff(np.signbit(x), axis=1) != 0).mean(axis=1)
    return np.column_stack(
        [
            shape,
            np.log10(peak),
            np.log10(rms),
            centroid,
            spread,
            rolloff,
            flatness,
            dominant,
            peak_index * 1000.0 / rate,
            (decay_index - peak_index) * 1000.0 / rate,
            crossings,
        ]
    )


def imu_features(windows: np.ndarray, rate: float = IMU_RATE_HZ) -> np.ndarray:
    """Level and band energies of each IMU axis. Windows have shape (taps, samples, axes).

    Per axis: log10 of the RMS value and of the peak, then log10 of the energy in each band of
    `IMU_BAND_EDGES_HZ` minus the log10 of the total energy of the axis. The mean of each axis
    (gravity and offsets) is removed first.
    """
    x = np.asarray(windows, dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    rms = np.sqrt((x**2).mean(axis=1))
    peak = np.abs(x).max(axis=1)
    power = np.abs(np.fft.rfft(x * np.hanning(x.shape[1])[None, :, None], axis=1)) ** 2
    frequencies = np.fft.rfftfreq(x.shape[1], 1.0 / rate)
    bands = _band_energies(power.transpose(0, 2, 1), frequencies, np.asarray(IMU_BAND_EDGES_HZ))
    total = power.sum(axis=1) + EPSILON
    shape = np.log10(bands + EPSILON) - np.log10(total)[:, :, None]
    level = np.stack([np.log10(rms + EPSILON), np.log10(peak + EPSILON)], axis=2)
    return np.concatenate([level, shape], axis=2).reshape(x.shape[0], -1)


def time_differences(times: dict[str, np.ndarray], boards: tuple[str, ...]) -> np.ndarray:
    """Onset time of each board minus the onset time of the first board, in milliseconds.

    `times[b]` holds the onset times of board `b` on the shared clock. A tap without a shared time
    has NaN in its row. The result has `len(boards) - 1` columns.
    """
    first = np.asarray(times[boards[0]], dtype=np.float64)
    return np.column_stack([np.asarray(times[b], dtype=np.float64) - first for b in boards[1:]])


def normalise_per_tap(differences: np.ndarray) -> np.ndarray:
    """Arrival times of each tap, standardised across the boards of that tap.

    `differences` is the result of `time_differences`. The result has one column for each board: the
    difference of the first board is zero, and it is part of the vector. Each row then has mean 0 and
    standard deviation 1. A common factor on the differences of a tap, for example a change of the wave
    speed, does not change its row. The choice of the first board does not change the values either.
    A tap with a missing time has NaN in its full row.

    Without the zero of the first board, three boards would give two components, and their standardised
    values would keep only the sign of their difference. Xiao et al. 2025 (arXiv 2501.18393) also
    normalise each vector of time differences of arrival, but with another formula: they divide it by its
    Euclidean norm. As they define it, the vector holds the zero of the anchor sensor, the sensor that
    the wave reaches first.

    A tap with a very small spread of its differences gets values of the same size as any other tap. Its
    values then come mostly from timing noise.
    """
    differences = np.asarray(differences, dtype=np.float64)
    times = np.column_stack([np.zeros(len(differences)), differences])
    centred = times - times.mean(axis=1, keepdims=True)
    return centred / (times.std(axis=1, keepdims=True) + EPSILON)


def time_inputs(differences: np.ndarray, normalisation: str) -> np.ndarray:
    """The time columns of the models: the raw differences (ms), their per-tap normalisation, or both."""
    if normalisation == "none":
        return differences
    if normalisation == "per-tap":
        return normalise_per_tap(differences)
    if normalisation == "both":
        return np.column_stack([differences, normalise_per_tap(differences)])
    raise ValueError(f"unknown time-difference normalisation: {normalisation}")
