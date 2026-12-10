"""Signals and clocks of the take of one board.

`scripts/label_sequence.py` and `scripts/gate_analysis.py` use this module. Thus both scripts measure
the same levels on the same time base.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .sync import BLOCK, FS, BoardClock, align, fit_take, lower_envelope_fit, usable
from .taps import frame_power

HOP = 32  # samples per energy frame (2 ms)
HIGH_PASS_HZ = 300  # The table rings below 200 Hz.
LOW_BAND_HZ = (20, 200)
IMU_BEFORE_S = 0.005  # start of the accelerometer window before the audio sample
IMU_AFTER_S = 0.040  # end of the accelerometer window after the audio sample
IMU_NOISE_START_S = 0.300  # start of the noise reference before the audio sample
IMU_NOISE_STOP_S = 0.050  # end of the noise reference before the audio sample


def energy_db(x: np.ndarray, hop: int = HOP) -> np.ndarray:
    """Energy of each frame in dB. The DC level stays in the signal."""
    return 10 * np.log10(frame_power(x, hop) + 1e-9)


class BoardTake:
    """Audio, accelerometer and clock fits of the take of one board."""

    def __init__(self, name: str, path: Path):
        z = np.load(path)
        self.name = name
        self.audio = z["audio"].astype(np.float64)
        self.audio -= np.median(self.audio)
        sequence = z["seq"].astype(np.int64)
        if np.any(np.diff(sequence) != 1):
            raise ValueError(f"board {name}: sequence gaps are not supported")
        block_end = (sequence - int(sequence[0]) + 1) * BLOCK
        host_slope, host_intercept, residual = lower_envelope_fit(block_end.astype(float), z["audio_host_time"])
        self.host_fit = np.array([host_slope, host_intercept])
        self.host_floor_ms = float(np.percentile(residual, 50) * 1e3)
        self.clock = fit_take(z)
        self.shared_block_time: np.ndarray | None = None
        # Board clock for the IMU: audio and IMU frames carry the board time in microseconds.
        audio_us = np.unwrap(z["audio_timestamp"].astype(np.float64), period=2.0**32)
        self.board_fit = np.polyfit(block_end.astype(float), audio_us, 1)
        frame_us = np.unwrap(z["imu_frame_timestamp"].astype(np.float64), period=2.0**32)
        frame_sequence = z["imu_frame_seq"].astype(np.int64)
        if np.any(np.diff(frame_sequence) != z["imu_frame_len"][:-1]):
            raise ValueError(f"board {name}: IMU frame gaps are not supported")
        frame_end = frame_sequence - int(frame_sequence[0]) + z["imu_frame_len"] - 1
        self.imu_fit = np.polyfit(frame_end.astype(float), frame_us, 1)  # IMU sample index -> board us
        accel = z["imu"][:, :3].astype(np.float64)
        self.accel = accel - np.median(accel, axis=0)
        high_pass_filter = butter(4, HIGH_PASS_HZ, "hp", fs=FS, output="sos")
        self.high = sosfiltfilt(high_pass_filter, self.audio)  # zero phase: detection and levels
        self.low = sosfiltfilt(butter(4, LOW_BAND_HZ, "bp", fs=FS, output="sos"), self.audio)
        self.high_db = energy_db(self.high)
        self.low_db = energy_db(self.low)
        self.high_floor = float(np.median(self.high_db))
        self.low_floor = float(np.median(self.low_db))

    def host_time(self, n):
        return np.polyval(self.host_fit, n)

    def time(self, n):
        """Time of audio sample n in seconds, on the selected clock (see `use_shared_clock`)."""
        if self.shared_block_time is not None:
            return self.clock.frames(n) / 1000
        return self.host_time(n)

    def sample(self, t):
        """Audio sample at time t in seconds, on the selected clock."""
        if self.shared_block_time is not None:
            block = np.clip(
                np.searchsorted(self.shared_block_time, t, side="right") - 1, 0, len(self.shared_block_time) - 1
            )
            return BLOCK * block + (t - self.shared_block_time[block]) * (
                1000 * self.clock.ticks_per_frame / self.clock.ticks_per_sample
            )
        return (t - self.host_fit[1]) / self.host_fit[0]

    def levels(self, n: int) -> tuple[float, float]:
        """High-pass level in the first 20 ms and low band level in the first 60 ms after sample n."""
        i = max(0, n // HOP)
        high = self.high_db[max(0, i - 3) : i + 10].max() - self.high_floor
        low = self.low_db[max(0, i - 3) : i + 30].max() - self.low_floor
        return float(high), float(low)

    def imu_index(self, n: float) -> float:
        """IMU sample index (fractional) at audio sample n."""
        us = np.polyval(self.board_fit, n)
        return (us - self.imu_fit[1]) / self.imu_fit[0]

    @property
    def imu_rate(self) -> float:
        """IMU sample rate in Hz, measured on the board clock."""
        return 1e6 / self.imu_fit[0]

    def imu_level(self, n: float) -> float:
        """Peak accelerometer deviation in [-5, +40] ms around audio sample n, dB above the noise before."""
        j = round(self.imu_index(n))
        rate = self.imu_rate
        a, b = j - int(IMU_BEFORE_S * rate), j + int(IMU_AFTER_S * rate)
        na, nb = j - int(IMU_NOISE_START_S * rate), j - int(IMU_NOISE_STOP_S * rate)
        if na < 0 or b > len(self.accel):
            return float("nan")
        pre = self.accel[na:nb]
        base = np.median(pre, axis=0)
        noise = np.sqrt(np.mean((pre - base) ** 2)) + 1e-9
        peak = np.abs(self.accel[a:b] - base).max()
        return float(20 * np.log10(peak / noise))


def use_shared_clock(boards: dict[str, BoardTake]) -> bool:
    """Use one time base for the entire take."""
    clocks: dict[str, BoardClock] = {name: b.clock for name, b in boards.items() if b.clock is not None}
    if len(clocks) != len(boards):
        print("time base: host arrival times (missing usable sync frames)")
        return False
    reasons = usable(clocks, align(clocks))
    if reasons:
        print("time base: host arrival times (" + ", ".join(reasons) + ")")
        return False
    for name, clock in clocks.items():
        boards[name].shared_block_time = clock.frames(np.arange(len(clock.audio_block)) * BLOCK) / 1000
    print("time base: shared USB frame clock")
    return True
