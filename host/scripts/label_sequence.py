"""Assign each tap of one continuous take to its square.

In the take, the operator taps a grid of squares in a known order: row 0 (far edge) to the last
row, and in each row column 0 (left) to the last column. The operator taps each square a fixed
number of times (2 by default), then moves to the next square. This script finds the taps,
rejects the other events, and gives a square label p<column>_<row> to each tap.

    python scripts/label_sequence.py <session directory> <take label> \\
        [--boards "A=30,70 B=140,60 C=50,10"] [--columns 16] [--rows 8] [--taps 2] \\
        [--reverse-rows] [--missing-row <tap-order row>] [--trim-setup-taps] [--output <directory>]

Input: the files <board>_<take label>_<stamp>.npz of all boards in the session directory
(fields: see `save_take` in scripts/record.py). The script does not change them.

Output, in the session directory (or in --output):

- <take label>_labels.csv: one row per kept tap. Columns: label, tap (1, 2, ... in the square),
  onset_<board> (refined onset, fractional sample index in the audio of that board),
  host_time_s (earliest onset in seconds from the start of the take, in the selected time base),
  time_difference_<board>_A_ms (onset time of the board minus the onset time of board A),
  level_<board>_db (high-pass level), accelerometer_<board>_db (accelerometer peak), confidence (high,
  medium, low) and reason (empty for high confidence).
- <take label>_rejected.csv: one row per rejected event: time, boards that heard it, high-pass
  level, 20-200 Hz level and accelerometer peak of each board, and reason.

Method:

1. Time base. If every board has a usable fit, the script aligns the USB start-of-frame
   counters. It uses this shared time for detection and for the refined onsets. Otherwise,
   it uses the host arrival time of each audio block (`audio_host_time`). The transfer delay
   is non-negative. The script fits the lower envelope of host time against sample index
   (the lowest 5 % of the residuals, iterated). The position model fits the offset caused by
   constant differences in transfer delay between boards.
2. Candidate events. A zero-phase 300 Hz high-pass filter removes the low-frequency ringing of
   the table (below 200 Hz, for about 0.5 s after a tap, with weaker peaks every 0.13 s to
   0.26 s that an energy detector takes for new events). With host time, a candidate is a
   frame of 2 ms where the high-pass energy is 10 dB above the median floor and 8 dB above
   the minimum of the previous 60 ms. Of two candidates less than 0.15 s apart, the script
   removes the weaker candidate. It merges candidates from different boards within 30 ms.
   With shared time, it interpolates the 2 ms energy frames onto one time grid. It detects
   peaks of the median level across boards. The peaks must be 10 dB above the floor, have
   at least 8 dB of prominence above the surrounding level and be at least 0.15 s apart.
3. Features. For each board: peak high-pass level (dB above floor, first 20 ms), peak level
   of the 20-200 Hz band (dB above its floor; footsteps arrive through the legs and are low
   frequency), peak deviation of the accelerometer (dB above the noise of the 250 ms before)
   and a refined onset. With host time, the event centre is the median over the boards of
   the first frame within 10 dB of the maximum energy in the 30 ms after the coarse onset.
   With shared time, the script follows the median peak backwards for up to 30 ms. It uses
   the start of the contiguous frames within 10 dB of the peak. The refined onset uses a causal 300 Hz
   high-pass signal. The script searches 15 ms on each side of the centre with host time.
   With shared time, it searches 6 ms on each side on every board, even without a coarse
   rise on that board. If that search fails, it retries at 5 times the noise standard
   deviation, then uses the 15 ms search at the original threshold. The onset is the first sample that
   exceeds 8 times the noise standard deviation (the 35 ms before the search window) and 5 %
   of the peak, and that is followed within 3 ms by 30 % of the peak. The second condition
   skips a weak contact just before the tap. Linear interpolation between samples gives a
   fraction of a sample.
4. Taps. A tap needs a refined onset on every board. With host time, a strong tap needs
   40 dB or more on every board. With shared time it needs 35 dB or more on every board and
   an accelerometer peak of at least 12 dB above noise on one board. A weak tap needs 25 dB
   or more on every board, the same accelerometer peak, and at least 0.25 s from any strong
   tap. The script considers weak taps from 10 s before the first strong tap to 5 s after
   the last strong tap. With host time, it groups taps less than 0.6 s apart. With shared
   time, it estimates short and long gaps five percentile points on each side of the
   expected fraction of gaps within a square. The ordinary limit is the short gap
   plus 0.14 s, up to 0.65 s and no higher than the midpoint of the estimates. If each
   time difference is within 0.12 ms of the square median, the limit can extend
   by up to 0.15 s, to at most 0.8 s. The extended limit can pass the midpoint by one
   tenth of the separation between the estimates. The script warns if the estimates
   differ by less than 0.25 s. It can remove runs of up to three squares at the start
   or end if the pause is over 1.75 times the median square gap. It trims automatically
   only when trimming resolves a row count or size error without leaving a row short
   of squares. Use --trim-setup-taps to apply the pause test to a take with known setup
   taps. A pause can also separate real taps. For a row with exactly two taps per
   expected square and more than two extra groups, it can join consecutive single
   taps when their relative timing and time differences agree. It keeps existing
   pairs and marks the regrouped row low confidence.
5. Rows. A square starts a new row when the time difference B - A (median of its taps) is
   more than 1 ms larger than in the previous square: a row ends at the right edge (near B)
   and the next one starts at the left edge (near A). With shared time, it also compares
   the median of up to three squares on each side for a sustained jump. It uses strong
   taps to estimate a square's time differences when possible. If the row count is
   short, name each absent row with --missing-row in tap order, starting at zero. The
   script suggests an absent row only when one row jump stands out. It checks a named
   row only against a clear timing jump, when one exists. Otherwise it does not check
   the declaration. A wrong row writes wrong labels. Each detected row must have a square
   count within two of the expected count.
6. Position model. For each board X other than the first board R, the time difference is
   (|p - X| - |p - R|) / v + o_X + a polynomial of degree 2 in (x, y), fitted by least
   squares on the labelled squares (p: square centre, v: speed, o_X: offset). A dynamic
   programming alignment then matches the squares, in time order, to the grid positions, in
   tap order. The alignment can skip a position or mark a square as extra. The cost of
   a match is the squared distance between the measured and predicted time differences,
   in units of the residual standard deviation. The fit and the alignment run three
   times. The first fit uses complete rows. With shared time, it can also start from rows
   with one square fewer or more if no row is complete. It spreads these first positions
   evenly across each row. It aligns within each detected row with a residual standard
   deviation of at least 0.04 ms and a skip cost of 49. The first board must be the left
   board A and the second board must be the
   right board B. The fitted speed is not identifiable from this model because its geometric term
   is nearly collinear with the degree-2 polynomial. It is not a physical result.
7. Order check. For each row: the rank correlation of the time difference with the
   column, the fit of the found order, of the order shifted by one column and of the
   reversed order against the model of the other rows and against the neighbouring rows,
   and the waveform similarity with the previous row at column offsets -1, 0 and +1. A fit
   with geometry only (speed and offsets, board positions of --boards) compares the two
   directions of the rows. With --reverse-rows, the first tapped row gets the last row
   label (row 7 for 8 rows): use it if the geometry fit shows that the rows were tapped
   from the largest y to the smallest y in the frame of the board positions.
8. Confidence. high: strong tap, the square has the expected number of taps, the time
   differences are less than 3 standard deviations from the model and less than 0.5 ms
   from the other taps of the square. medium: weak tap, or 3 to 5 standard deviations from
   the model, or more than 0.5 ms from the other taps of the square. low: more than 5
   standard deviations from the model, or a square with an unexpected number of taps.
   With shared time, confidence is also low for each tap in a row with an unexpected
   detected or matched square count, when the other rows strongly support a one-column
   shift, or for a time difference greater than the board spacing allows at 350 m/s
   plus 0.35 ms of onset allowance.

Limitations:

- The order of the take is an assumption. The alignment can assign the wrong column
  when a square is missing or repeated. Two neighbouring squares can have similar time
  differences, including in the middle of the row. A skipped square and a repeated
  square in the same row can leave the expected square count. The shift check only finds
  a whole-row shift. A skipped square hidden behind a surplus pair in the same row can
  still write labels shifted by one column with high confidence.
- With host time, the offsets o_X include a constant difference of transfer delay
  between the boards. With shared time, a tap can still have an uncertain onset when
  one board hears several arrivals close together.
- Row jumps cannot locate an absent first or last row. The shared-time alignment
  requires the operator to identify any absent row.
- The polynomial of the position model follows the edges of the table only partly: near
  the edges, residuals reach 5 standard deviations.
- The levels depend on the force of the tap. The script uses them only to tell taps from
  other events, not to find positions.
"""

from __future__ import annotations

import argparse
import csv
import glob
import itertools
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.optimize import least_squares
from scipy.signal import butter, find_peaks, sosfilt, sosfiltfilt

from touchwood.sync import BoardClock, fit_take, lower_envelope_fit, usable
from touchwood.sync import align as align_clocks

FS = 16_000
BLOCK = 256
HOP = 32  # samples per energy frame (2 ms)

CANDIDATE_ABOVE_FLOOR_DB = 10.0
CANDIDATE_RISE_DB = 8.0
CANDIDATE_LOOKBACK_S = 0.06
CANDIDATE_SUPPRESSION_S = 0.15
MERGE_TOLERANCE_S = 0.03
STRONG_TAP_DB = 40.0
SHARED_STRONG_TAP_DB = 35.0
SHARED_PICK_HALF_WINDOW = 96  # 6 ms
SHARED_PICK_NOISE_FACTOR = 5.0
WEAK_TAP_DB = 25.0
SAME_SQUARE_S = 0.6
SHARED_SAME_SQUARE_S = 0.65
SHARED_SAME_SQUARE_LIMIT_S = 0.8
SHARED_TIME_DIFFERENCE_MATCH_MS = 0.12
GAP_PERCENTILE_MARGIN = 5  # Estimate short and long gaps on either side of the expected split.
SHORT_GAP_ALLOWANCE_S = 0.14  # Allow slower repeats within one take.
MATCHED_GAP_ALLOWANCE_S = 0.15  # Allow a slower repeat when its timing vector agrees.
MATCHED_GAP_FRACTION = 0.1  # Limit how far a timing match can extend past the midpoint towards the long gaps.
GAP_WARNING_S = 0.25  # Warn when the estimates leave little room for differences in rhythm.
SETUP_PAUSE_RATIO = 1.75  # A setup run must be separated by a longer pause than the typical square gap.
SETUP_MAX_SQUARES = 3
RHYTHM_MIN_S = 0.25
TIME_DIFFERENCE_MATCH_MS = 0.5
IMPACT_DB = 12.0  # accelerometer peak above its noise: the event is an impact on the table
ROW_JUMP_MS = 1.0
ROW_CONTEXT_SQUARES = (
    3  # Share three samples because both checks need repeat support; row context clamps at columns // 2.
)
COLUMN_SHIFT_COST_RATIO = 0.75  # Require both independent checks to improve by at least a quarter.
PICK_NOISE_FACTOR = 8.0
PICK_PEAK_FRACTION = 0.05
PICK_HALF_WINDOW = 240  # samples (15 ms) on each side of the centre
PICK_NOISE = 560  # samples (35 ms) of noise before the search window
PICK_MAIN = 48  # samples (3 ms) after the crossing, to reach 30 % of the peak
TAP_PERIOD_PADDING_BEFORE_S = 10.0
TAP_PERIOD_PADDING_AFTER_S = 5.0
REJECTION_PERIOD_PADDING_S = 1.0
SKIP_PENALTY = 25.0  # cost of a grid position without a square (squared standard deviations)
EXTRA_PENALTY = 25.0  # cost of a square without a grid position
SHARED_SKIP_PENALTY = 49.0  # Favour retaining a position unless the fit is poor.
MISSING_ROW_JUMP_RATIO = 1.5  # Suggest a gap only when the largest row jump stands out.
MIN_ROW_JUMPS = 4  # A few other transitions are needed to measure the typical size of a row jump.
MIN_TIMING_SPREAD_MS = 0.04  # Avoid over-weighting a board with nearly exact fit residuals.
MIN_PROPAGATION_SPEED_M_S = 350.0  # Conservative check for this table, given the measured directions.
ONSET_ALLOWANCE_MS = 0.35  # Allow for variation in onset picking and the propagation direction.


def energy_db(x: np.ndarray, hop: int = HOP) -> np.ndarray:
    n = len(x) // hop
    return 10 * np.log10((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-9)


class Board:
    """Audio, accelerometer and clock fits of one board."""

    def __init__(self, name: str, path: Path, position: tuple[float, float]):
        z = np.load(path)
        self.name = name
        self.position = np.asarray(position, float)
        self.audio = z["audio"].astype(np.float64)
        self.audio -= np.median(self.audio)
        sequence = z["seq"].astype(np.int64)
        if np.any(np.diff(sequence) != 1):
            raise ValueError(f"board {name}: sequence gaps are not supported by label_sequence.py")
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
            raise ValueError(f"board {name}: IMU frame gaps are not supported by label_sequence.py")
        frame_end = frame_sequence - int(frame_sequence[0]) + z["imu_frame_len"] - 1
        self.imu_fit = np.polyfit(frame_end.astype(float), frame_us, 1)  # IMU sample index -> board us
        accel = z["imu"][:, :3].astype(np.float64)
        self.accel = accel - np.median(accel, axis=0)
        high_pass_filter = butter(4, 300, "hp", fs=FS, output="sos")
        self.high = sosfiltfilt(high_pass_filter, self.audio)  # zero phase: detection and levels
        self.causal = sosfilt(butter(2, 300, "hp", fs=FS, output="sos"), self.audio)  # onsets
        self.low = sosfiltfilt(butter(4, [20, 200], "bp", fs=FS, output="sos"), self.audio)
        self.high_db = energy_db(self.high)
        self.low_db = energy_db(self.low)
        self.high_floor = float(np.median(self.high_db))
        self.low_floor = float(np.median(self.low_db))

    def host_time(self, n):
        return np.polyval(self.host_fit, n)

    def time(self, n):
        if self.shared_block_time is not None:
            return self.clock.frames(n) / 1000
        return self.host_time(n)

    def sample(self, t):
        if self.shared_block_time is not None:
            block = np.clip(
                np.searchsorted(self.shared_block_time, t, side="right") - 1, 0, len(self.shared_block_time) - 1
            )
            return BLOCK * block + (t - self.shared_block_time[block]) * (
                1000 * self.clock.ticks_per_frame / self.clock.ticks_per_sample
            )
        return (t - self.host_fit[1]) / self.host_fit[0]

    def candidates(self) -> tuple[np.ndarray, np.ndarray]:
        """Coarse onsets (sample of the first frame) and peak levels (dB above floor)."""
        e = self.high_db
        k = int(CANDIDATE_LOOKBACK_S * FS / HOP)
        previous_min = minimum_filter1d(e, k, origin=(k - 1) // 2)
        previous_min = np.r_[e[0], previous_min[:-1]]
        hit = (e > self.high_floor + CANDIDATE_ABOVE_FLOOR_DB) & (e - previous_min > CANDIDATE_RISE_DB)
        starts = np.flatnonzero(hit & ~np.r_[False, hit[:-1]])
        peak = np.array([e[i : i + 10].max() - self.high_floor for i in starts])
        kept: list[int] = []
        window = CANDIDATE_SUPPRESSION_S * FS / HOP
        for j in np.argsort(-peak):
            if all(abs(starts[j] - starts[m]) >= window for m in kept):
                kept.append(j)
        kept.sort()
        return starts[kept] * HOP, peak[kept]

    def main_rise(self, n: int) -> int:
        """First sample, at most 30 ms after the coarse onset n, where the energy is within 10 dB of its maximum."""
        i = n // HOP
        e = self.high_db[i : i + 15]
        return int((i + np.flatnonzero(e >= e.max() - 10.0)[0]) * HOP)

    def levels(self, n: int) -> tuple[float, float]:
        """High-pass level in the first 20 ms and low band level in the first 60 ms after sample n."""
        i = max(0, n // HOP)
        high = self.high_db[max(0, i - 3) : i + 10].max() - self.high_floor
        low = self.low_db[max(0, i - 3) : i + 30].max() - self.low_floor
        return float(high), float(low)

    def imu_level(self, n: float) -> float:
        """Peak accelerometer deviation in [-5, +40] ms around audio sample n, dB above the noise before."""
        us = np.polyval(self.board_fit, n)
        j = round((us - self.imu_fit[1]) / self.imu_fit[0])
        rate = 1e6 / self.imu_fit[0]
        a, b = j - int(0.005 * rate), j + int(0.040 * rate)
        na, nb = j - int(0.300 * rate), j - int(0.050 * rate)
        if na < 0 or b > len(self.accel):
            return float("nan")
        pre = self.accel[na:nb]
        base = np.median(pre, axis=0)
        noise = np.sqrt(np.mean((pre - base) ** 2)) + 1e-9
        peak = np.abs(self.accel[a:b] - base).max()
        return float(20 * np.log10(peak / noise))

    def pick_onset(
        self, center: float, half_window: int = PICK_HALF_WINDOW, noise_factor: float = PICK_NOISE_FACTOR
    ) -> float:
        """Refined onset (fractional sample) near sample `center`, see step 3 of the module docstring."""
        c = round(center)
        lo = c - half_window
        if lo - PICK_NOISE < 0 or c + half_window + PICK_MAIN > len(self.causal):
            return float("nan")
        noise = self.causal[lo - PICK_NOISE : lo]
        mu, sd = noise.mean(), noise.std() + 1e-9
        w = np.abs(self.causal[lo : c + half_window + PICK_MAIN] - mu)
        peak = w[: 2 * half_window].max()
        threshold = max(noise_factor * sd, PICK_PEAK_FRACTION * peak)
        # The first crossing followed within 3 ms by 30 % of the peak: a weak contact before
        # the tap does not reach this level and is skipped.
        for i in np.flatnonzero(w[: 2 * half_window] > threshold):
            if i > 0 and w[i : i + PICK_MAIN].max() >= 0.3 * peak:
                a0, a1 = w[i - 1], w[i]
                return float(lo + i - 1 + (threshold - a0) / (a1 - a0))
        return float("nan")


def use_shared_clock(boards: dict[str, Board]) -> bool:
    """Use one time base for the entire take."""
    clocks: dict[str, BoardClock] = {name: b.clock for name, b in boards.items() if b.clock is not None}
    if len(clocks) != len(boards):
        print("time base: host arrival times (missing usable sync frames)")
        return False
    reasons = usable(clocks, align_clocks(clocks))
    if reasons:
        print("time base: host arrival times (" + ", ".join(reasons) + ")")
        return False
    for name, clock in clocks.items():
        boards[name].shared_block_time = clock.frames(np.arange(len(clock.audio_block)) * BLOCK) / 1000
    print("time base: shared USB frame clock")
    return True


@dataclass
class Event:
    time: float  # coarse event time in the selected clock (s)
    coarse: dict[str, int] = field(default_factory=dict)
    level: dict[str, float] = field(default_factory=dict)
    low: dict[str, float] = field(default_factory=dict)
    imu: dict[str, float] = field(default_factory=dict)
    onset: dict[str, float] = field(default_factory=dict)  # refined, fractional sample
    onset_time: dict[str, float] = field(default_factory=dict)  # refined onset in the selected clock
    retried: bool = False
    kind: str = ""  # strong, weak, or empty (rejected)
    reason: str = ""
    square: int = -1

    @property
    def min_level(self) -> float:
        return min(self.level.values())

    def time_difference(self, boards: list[str]) -> np.ndarray:
        """Onset time of each board after the first, minus that of the first board (ms)."""
        ref = self.onset_time[boards[0]]
        return np.array([(self.onset_time[b] - ref) * 1e3 for b in boards[1:]])


def find_events(boards: dict[str, Board]) -> list[Event]:
    found = []
    for name, board in boards.items():
        onsets, peaks = board.candidates()
        for n, p in zip(onsets, peaks):
            found.append((float(board.time(n)), name, int(n), float(p)))
    found.sort()
    events: list[Event] = []
    for t, name, n, p in found:
        if not events or t - events[-1].time > MERGE_TOLERANCE_S:
            events.append(Event(time=t))
        e = events[-1]
        if name not in e.coarse or p > e.level[name]:
            e.coarse[name] = n
            e.level[name] = p
    for e in events:
        center = float(np.median([boards[b].time(boards[b].main_rise(n)) for b, n in e.coarse.items()]))
        for name, board in boards.items():
            n = board.sample(center)
            if 2000 < n < len(board.audio) - 2000:
                e.level[name], e.low[name] = board.levels(int(n))
                e.imu[name] = board.imu_level(n)
        if all(b in e.coarse for b in boards):
            for name, board in boards.items():
                e.onset[name] = board.pick_onset(board.sample(center))
                if np.isfinite(e.onset[name]):
                    e.onset_time[name] = float(board.time(e.onset[name]))
    return events


def find_shared_events(boards: dict[str, Board]) -> list[Event]:
    """Detect impacts in the median high-pass energy on the shared clock."""
    origin = max(float(board.time(2000)) for board in boards.values())
    end = min(float(board.time(len(board.audio) - 2000)) for board in boards.values())
    times = np.arange(origin, end, HOP / FS)
    energy = np.array(
        [
            np.interp(times, board.time(np.arange(len(board.high_db)) * HOP), board.high_db) - board.high_floor
            for board in boards.values()
        ]
    )
    median_energy = np.median(energy, axis=0)
    peaks, _ = find_peaks(
        median_energy,
        height=float(np.median(median_energy)) + CANDIDATE_ABOVE_FLOOR_DB,
        prominence=CANDIDATE_RISE_DB,
        distance=CANDIDATE_SUPPRESSION_S * FS / HOP,
    )
    events = []
    for peak in peaks:
        start = max(0, peak - 15)
        below = np.flatnonzero(median_energy[start:peak] < median_energy[peak] - 10.0)
        rise = start + below[-1] + 1 if len(below) else start
        center = times[rise]
        event = Event(time=float(center))
        for (name, board), board_energy in zip(boards.items(), energy):
            sample = board.sample(center)
            event.level[name], event.low[name] = board.levels(int(sample))
            event.imu[name] = board.imu_level(sample)
            if board_energy[rise] >= CANDIDATE_ABOVE_FLOOR_DB:
                event.coarse[name] = int(sample)
            onset = board.pick_onset(sample, SHARED_PICK_HALF_WINDOW)
            if not np.isfinite(onset):
                event.retried = True
                onset = board.pick_onset(sample, SHARED_PICK_HALF_WINDOW, SHARED_PICK_NOISE_FACTOR)
            if not np.isfinite(onset):
                onset = board.pick_onset(sample)
            if np.isfinite(onset):
                event.onset[name] = onset
                event.onset_time[name] = float(board.time(onset))
        events.append(event)
    return events


def square_gap_limits(taps: list[Event], taps_per_square: int) -> tuple[float, float]:
    """Estimate the upper end of the short gaps and the start of the longer gaps."""
    if len(taps) < 5:
        return SHARED_SAME_SQUARE_S, SHARED_SAME_SQUARE_LIMIT_S
    split = 100 * (taps_per_square - 1) / taps_per_square
    short, long = np.percentile(
        np.diff([tap.time for tap in taps]), [split - GAP_PERCENTILE_MARGIN, min(100, split + GAP_PERCENTILE_MARGIN)]
    )
    if long - short < GAP_WARNING_S:
        print(f"warning: short and long tap gaps are close ({short:.3f} s and {long:.3f} s); check square counts")
    midpoint = (short + long) / 2
    limit = min(SHARED_SAME_SQUARE_S, short + SHORT_GAP_ALLOWANCE_S, midpoint)
    extended = min(
        SHARED_SAME_SQUARE_LIMIT_S, limit + MATCHED_GAP_ALLOWANCE_S, midpoint + MATCHED_GAP_FRACTION * (long - short)
    )
    return limit, extended


def group_squares(
    taps: list[Event], shared_boards: list[str] | None = None, taps_per_square: int = 2
) -> list[list[Event]]:
    if shared_boards is not None and taps_per_square == 1:
        return [[tap] for tap in taps]
    ordinary, extended = (
        square_gap_limits(taps, taps_per_square) if shared_boards is not None else (SAME_SQUARE_S, SAME_SQUARE_S)
    )
    squares: list[list[Event]] = []
    for tap in taps:
        if squares:
            square = squares[-1]
            gap = tap.time - square[-1].time
            limit = ordinary
            if shared_boards is not None and limit <= gap < extended:
                median = np.median([event.time_difference(shared_boards) for event in square], axis=0)
                if np.max(np.abs(tap.time_difference(shared_boards) - median)) <= SHARED_TIME_DIFFERENCE_MATCH_MS:
                    limit = extended
            if gap < limit:
                square.append(tap)
                continue
        squares.append([tap])
    return squares


def setup_bounds(squares: list[list[Event]], columns: int) -> tuple[int, int]:
    """Find short edge runs separated from the tapping sequence by a long pause."""
    gaps = np.array([after[0].time - before[-1].time for before, after in itertools.pairwise(squares)])
    edge = min(SETUP_MAX_SQUARES, columns - 1, len(gaps) // 3)
    if edge < 1:
        return 0, len(squares)
    pauses = np.flatnonzero(gaps > SETUP_PAUSE_RATIO * np.median(gaps))
    first = max((i + 1 for i in pauses if i < edge), default=0)
    last = min((i + 1 for i in pauses if i >= len(gaps) - edge), default=len(squares))
    return first, last


def square_features(squares: list[list[Event]], names: list[str], shared_clock: bool) -> np.ndarray:
    features = []
    for square in squares:
        events = square
        if shared_clock:
            events = [event for event in square if event.kind == "strong"] or square
        features.append(np.median([event.time_difference(names) for event in events], axis=0))
    return np.array(features)


def row_starts(features: np.ndarray, columns: int, shared_clock: bool) -> list[int]:
    """Detect row boundaries from sustained jumps of the B-A time difference."""
    starts = [0]
    context = max(1, min(ROW_CONTEXT_SQUARES, columns // 2))
    for i in range(1, len(features)):
        rise = features[i, 0] - features[i - 1, 0]
        if shared_clock:
            left = np.median(features[max(i - context, 0) : i, 0])
            right = np.median(features[i : i + context, 0])
            rise = min(rise, right - left)
        if rise > ROW_JUMP_MS:
            starts.append(i)
    return [*starts, len(features)]


def trim_setup_taps(squares, features, starts, columns, expected_rows, force):
    """Trim automatically only if the result has the expected rows and no square deficit."""
    first, last = setup_bounds(squares, columns)
    if first == 0 and last == len(squares):
        return squares, features, starts
    sizes = np.diff(starts)
    if not force and len(sizes) == expected_rows and np.all(np.abs(sizes - columns) <= 2):
        return squares, features, starts
    trimmed_starts = row_starts(features[first:last], columns, shared_clock=True)
    trimmed_sizes = np.diff(trimmed_starts)
    if not force and (
        len(trimmed_sizes) != expected_rows or np.any(trimmed_sizes < columns) or np.any(trimmed_sizes > columns + 2)
    ):
        return squares, features, starts
    setup = squares[:first] + squares[last:]
    for square in setup:
        for event in square:
            event.reason = "isolated run outside the tapping sequence"
    print(f"taps in isolated runs at the ends of the take: {sum(map(len, setup))}")
    return squares[first:last], features[first:last], trimmed_starts


def join_split_pairs(squares: list[list[Event]], columns: int, names: list[str]) -> list[list[Event]]:
    """Try to join obvious split pairs in a row with the expected total tap count."""
    if len(squares) <= columns + 2 or sum(map(len, squares)) != 2 * columns:
        return squares
    if any(len(square) > 2 for square in squares):
        return squares
    taps = list(itertools.chain.from_iterable(squares))
    gaps = np.diff([tap.time for tap in taps])
    # Each new pair must preserve any pair that the original grouping found.
    by_time = {square[0].time: square for square in squares}
    pairs = []
    for i in range(0, len(taps), 2):
        first, second = taps[i : i + 2]
        if first.time not in by_time:
            return squares
        if len(by_time[first.time]) == 1:
            neighbours = [gaps[j] for j in (i - 1, i + 1) if 0 <= j < len(gaps)]
            difference = np.max(np.abs(first.time_difference(names) - second.time_difference(names)))
            if not neighbours or gaps[i] >= max(neighbours) or difference > TIME_DIFFERENCE_MATCH_MS:
                return squares
            if second.time not in by_time or len(by_time[second.time]) != 1:
                return squares
        pairs.append([first, second])
    return pairs


class PositionModel:
    """Time differences of the boards against the first board as a function of the tap position."""

    def __init__(self, boards: dict[str, Board], columns: int = 16, rows: int = 8, pitch: float = 10.0):
        self.names = list(boards)
        self.positions = {b: boards[b].position for b in boards}
        self.width = columns * pitch
        self.height = rows * pitch
        self.params = None
        self.sigma = np.ones(len(self.names) - 1)

    def _design(self, p: np.ndarray, v: float) -> list[np.ndarray]:
        ref = self.positions[self.names[0]]
        x, y = (p[:, 0] - self.width / 2) / (self.width / 2), (p[:, 1] - self.height / 2) / (self.height / 2)
        poly = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
        geometric = [
            (np.linalg.norm(p - self.positions[b], axis=1) - np.linalg.norm(p - ref, axis=1)) * 10.0 / v
            for b in self.names[1:]
        ]  # cm / (m/s) * 10 = ms
        return [np.column_stack([g, poly]) for g in geometric]

    def fit(self, p: np.ndarray, f: np.ndarray) -> None:
        def solve(v):
            out = []
            for k, a in enumerate(self._design(p, v)):
                coef, *_ = np.linalg.lstsq(a[:, 1:], f[:, k] - a[:, 0], rcond=None)
                out.append(coef)
            return out

        def residual(log_v):
            v = float(np.exp(log_v[0]))
            r = []
            for k, (a, coef) in enumerate(zip(self._design(p, v), solve(v))):
                r.append(f[:, k] - a[:, 0] - a[:, 1:] @ coef)
            return np.concatenate(r)

        best = least_squares(residual, x0=[np.log(800.0)])
        v = float(np.exp(best.x[0]))
        self.params = (v, solve(v))
        r = residual(best.x).reshape(len(self.names) - 1, -1)
        self.sigma = np.sqrt(np.mean(r**2, axis=1))

    def predict(self, p: np.ndarray) -> np.ndarray:
        v, coefs = self.params
        return np.stack([a[:, 0] + a[:, 1:] @ c for a, c in zip(self._design(p, v), coefs)], axis=1)


def align(features: np.ndarray, predicted: np.ndarray, sigma: np.ndarray, skip_penalty: float = SKIP_PENALTY):
    """Match squares (time order) to grid positions (tap order) with skips and extras.

    Returns, for each square, the index of its grid position or -1 (extra square), and the
    match cost of each square.
    """
    n, m = len(features), len(predicted)
    cost = (((features[:, None, :] - predicted[None, :, :]) / sigma) ** 2).sum(axis=2)
    total = np.full((n + 1, m + 1), np.inf)
    step = np.zeros((n + 1, m + 1), int)  # 1 match, 2 extra square, 3 skipped position
    total[0, :] = skip_penalty * np.arange(m + 1)
    total[:, 0] = EXTRA_PENALTY * np.arange(n + 1)
    step[0, 1:], step[1:, 0] = 3, 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (
                total[i - 1, j - 1] + cost[i - 1, j - 1],
                total[i - 1, j] + EXTRA_PENALTY,
                total[i, j - 1] + skip_penalty,
            )
            k = int(np.argmin(options))
            total[i, j], step[i, j] = options[k], k + 1
    match = np.full(n, -1)
    i, j = n, m
    while i > 0 or j > 0:
        s = step[i, j]
        if s == 1:
            match[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif s == 2:
            i -= 1
        else:
            j -= 1
    return match, np.array([cost[i, match[i]] if match[i] >= 0 else np.nan for i in range(n)])


def shared_rows(features, starts, columns, rows, missing_rows):
    """Map detected rows only after the operator identifies every absent row."""
    sizes = np.diff(starts)
    if np.any(np.abs(sizes - columns) > 2):
        raise SystemExit(
            f"invalid row sizes {sizes.tolist()}: expected {columns} squares per row within two squares. "
            "Use --missing-row <row> if a whole row was skipped, or --trim-setup-taps "
            "if extra taps at either end make an edge row too long."
        )
    expected = rows - len(missing_rows)
    if len(sizes) == rows and not missing_rows:
        return np.arange(rows)
    if len(sizes) < rows:
        medians = np.array([np.median(features[a:b], axis=0) for a, b in itertools.pairwise(starts)])
        jumps = np.linalg.norm(np.diff(medians, axis=0), axis=1)
        order = np.argsort(jumps)
        if len(order) >= MIN_ROW_JUMPS and jumps[order[-1]] > MISSING_ROW_JUMP_RATIO * jumps[order[-2]]:
            gap = int(order[-1] + 1)
            if not missing_rows and len(sizes) == rows - 1:
                print(f"Suggestion: check --missing-row {gap}. Row median jumps in ms: {np.round(jumps, 3).tolist()}")
            if missing_rows and len(sizes) == expected:
                row_order = np.delete(np.arange(rows), missing_rows)
                if row_order[gap] == row_order[gap - 1] + 1:
                    raise SystemExit(f"--missing-row contradicts the clear gap after detected row {gap - 1}")
        else:
            print("The missing row cannot be found from the row jumps.")
    if len(sizes) != expected:
        raise SystemExit(
            f"detected {len(sizes)} rows, expected {expected}. Check row boundaries and specify absent rows with --missing-row"
        )
    if missing_rows:
        missing_row_text = ", ".join(str(row) for row in missing_rows)
        print(
            f"Accepted --missing-row {missing_row_text}. The declaration is checked only against a clear "
            "timing jump when one exists, and otherwise is not checked. A wrong row writes wrong labels."
        )
    return np.delete(np.arange(rows), missing_rows)


def align_shared_squares(model, features, starts, centres, columns, row_order):
    """Seed from the best rows, then match within each detected row."""
    sizes = np.diff(starts)
    seed = np.flatnonzero(sizes == columns)
    if not len(seed):
        seed = np.flatnonzero(np.abs(sizes - columns) <= 1)
    if not len(seed):
        raise SystemExit("no row within one square of the expected count: cannot fit the position model")
    grid = centres.reshape(-1, columns, 2)
    positions = [np.linspace(grid[row_order[r], 0], grid[row_order[r], -1], sizes[r]) for r in seed]
    samples = [features[starts[r] : starts[r + 1]] for r in seed]
    model.fit(np.concatenate(positions), np.concatenate(samples))
    for iteration in range(3):
        model.sigma = np.maximum(model.sigma, MIN_TIMING_SPREAD_MS)
        predicted = model.predict(centres)
        match = np.full(len(features), -1)
        cost = np.full(len(features), np.nan)
        for row, (first, last) in zip(row_order, itertools.pairwise(starts)):
            offset = row * columns
            indices, cost[first:last] = align(
                features[first:last], predicted[offset : offset + columns], model.sigma, SHARED_SKIP_PENALTY
            )
            match[first:last] = np.where(indices >= 0, indices + offset, -1)
        if iteration < 2:
            kept = match >= 0
            model.fit(centres[match[kept]], features[kept])
    return match, cost


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    argument_parser.add_argument("session", type=Path)
    argument_parser.add_argument("label")
    argument_parser.add_argument("--boards", default="A=30,70 B=140,60 C=50,10", help="board positions in cm")
    argument_parser.add_argument("--columns", type=int, default=16)
    argument_parser.add_argument("--rows", type=int, default=8)
    argument_parser.add_argument("--taps", type=int, default=2, help="taps per square")
    argument_parser.add_argument(
        "--missing-row", type=int, action="append", default=[], help="absent row index in tap order, starting at zero"
    )
    argument_parser.add_argument(
        "--trim-setup-taps", action="store_true", help="discard isolated runs at the take ends"
    )
    argument_parser.add_argument("--pitch", type=float, default=10.0, help="cm between square centres")
    argument_parser.add_argument(
        "--reverse-rows",
        action="store_true",
        help="the first tapped row is the last row of the board frame (y = pitch * (rows - 0.5))",
    )
    argument_parser.add_argument(
        "--output", type=Path, help="directory of the CSV files (default: the session directory)"
    )
    args = argument_parser.parse_args()
    if args.taps < 1:
        argument_parser.error("--taps must be positive")
    if (
        len(set(args.missing_row)) != len(args.missing_row)
        or any(not 0 <= row < args.rows for row in args.missing_row)
        or len(args.missing_row) >= args.rows
    ):
        argument_parser.error("--missing-row requires distinct row indices and at least one recorded row")

    positions = {}
    for item in args.boards.split():
        name, xy = item.split("=")
        positions[name] = tuple(float(v) for v in xy.split(","))
    boards = {}
    for name, position in positions.items():
        files = sorted(glob.glob(str(args.session / f"{name}_{args.label}_*.npz")))
        if len(files) != 1:
            raise SystemExit(f"board {name}: expected one file, found {files}")
        boards[name] = Board(name, Path(files[0]), position)
    names = list(boards)
    shared_clock = use_shared_clock(boards)
    if not shared_clock and (args.missing_row or args.trim_setup_taps):
        argument_parser.error("--missing-row and --trim-setup-taps require a shared clock")
    origin = min(float(b.time(0)) for b in boards.values())
    for b in boards.values():
        print(
            f"board {b.name}: {len(b.audio) / FS:.1f} s, clock {1 / b.host_fit[0]:.2f} Hz, "
            f"median host-time residual above the envelope {b.host_floor_ms:.3f} ms"
        )

    events = find_shared_events(boards) if shared_clock else find_events(boards)
    complete = [e for e in events if len(e.onset) == len(names) and not np.isnan(list(e.onset.values())).any()]
    strong_level = SHARED_STRONG_TAP_DB if shared_clock else STRONG_TAP_DB
    strong = [
        e for e in complete if e.min_level >= strong_level and (not shared_clock or max(e.imu.values()) >= IMPACT_DB)
    ]
    if not strong:
        raise SystemExit("no strong taps: cannot find the tapping period")
    for e in strong:
        e.kind = "strong"
    first, last = strong[0].time, strong[-1].time
    weak = [
        e
        for e in complete
        if not e.kind
        and e.min_level >= WEAK_TAP_DB
        and max(e.imu.values()) >= IMPACT_DB
        and first - TAP_PERIOD_PADDING_BEFORE_S < e.time < last + TAP_PERIOD_PADDING_AFTER_S
        and min(abs(e.time - s.time) for s in strong) >= RHYTHM_MIN_S
    ]
    for e in weak:
        e.kind = "weak"
        e.reason = f"weak tap ({e.min_level:.0f} dB, accelerometer {max(e.imu.values()):.0f} dB)"
    taps = sorted(strong + weak, key=lambda e: e.time)
    print(
        f"events: {len(events)}, heard by all boards: {len(complete)}, strong taps: {len(strong)}, weak taps: {len(weak)}"
    )
    if shared_clock:
        print(
            "shared detection: "
            f"{sum(len(event.coarse) < len(names) for event in taps)} taps without a coarse rise on every board, "
            f"{sum(event.retried for event in taps)} taps with an onset retry, "
            f"{sum(event.min_level < STRONG_TAP_DB for event in taps)} taps below 40 dB on at least one board"
        )
    squares = group_squares(taps, names if shared_clock else None, args.taps)
    features = square_features(squares, names, shared_clock)
    starts = row_starts(features, args.columns, shared_clock)
    if shared_clock:
        squares, features, starts = trim_setup_taps(
            squares, features, starts, args.columns, args.rows - len(args.missing_row), args.trim_setup_taps
        )
    regrouped = set()
    if shared_clock and args.taps == 2 and len(starts) - 1 == args.rows - len(args.missing_row):
        grouped = []
        new_starts = [0]
        for r, (a, b) in enumerate(itertools.pairwise(starts)):
            row = squares[a:b]
            pairs = join_split_pairs(row, args.columns, names)
            if len(pairs) != len(row):
                regrouped.add(r)
                print(f"detected row {r}: joined {len(row) - len(pairs)} split tap pairs")
            grouped.extend(pairs)
            new_starts.append(len(grouped))
        if regrouped:
            squares, starts = grouped, new_starts
            features = square_features(squares, names, shared_clock)

    # Grid coordinates use the frame of the board positions.
    grid = np.array([(c, r) for r in range(args.rows) for c in range(args.columns)])
    frame_row = np.arange(args.rows)[::-1] if args.reverse_rows else np.arange(args.rows)
    centres = (np.column_stack([grid[:, 0], frame_row[grid[:, 1]]]) + 0.5) * args.pitch
    row_sizes = np.diff(starts)
    print(
        f"squares: {len(squares)}; rows from the time-difference jumps: {len(row_sizes)}, squares per row: {row_sizes.tolist()}"
    )
    model = PositionModel(boards, args.columns, args.rows, args.pitch)
    counts_by_row = {}
    delay_limits = {}
    if shared_clock:
        row_order = shared_rows(features, starts, args.columns, args.rows, args.missing_row)
        regrouped = {row_order[r] for r in regrouped}
        counts_by_row = dict(zip(row_order, row_sizes))
        delay_limits = {
            (a, b): np.linalg.norm(boards[a].position - boards[b].position) * 10 / MIN_PROPAGATION_SPEED_M_S
            + ONSET_ALLOWANCE_MS
            for a, b in itertools.combinations(names, 2)
        }
        match, cost = align_shared_squares(model, features, starts, centres, args.columns, row_order)
    else:
        match = np.full(len(squares), -1)
        if len(row_sizes) == args.rows:
            for r, (a, b) in enumerate(itertools.pairwise(starts)):
                if b - a == args.columns:
                    match[a:b] = r * args.columns + np.arange(args.columns)
        if (match < 0).all():
            raise SystemExit("no complete row: cannot fit the position model")
        for _ in range(3):
            ok = match >= 0
            model.fit(centres[match[ok]], features[ok])
            match, cost = align(features, model.predict(centres), model.sigma)
    print(
        "position model: fitted speed is not a physical result; residual standard deviation "
        + ", ".join(f"{b}-{names[0]} {s:.3f} ms" for b, s in zip(names[1:], model.sigma))
    )
    shifted_rows = verify_order(model, squares, features, match, grid, centres, args, shared_clock)
    geometry_check(boards, features, match, grid, args)
    waveform_check(boards, squares, match, grid, args)

    # Labels and confidence.
    matched_by_row = Counter(grid[match[match >= 0], 1])
    kept_rows, used = [], set()
    for square_events, j, c in zip(squares, match, cost):
        if j < 0:
            for e in square_events:
                e.reason = (e.reason + "; " if e.reason else "") + "square not matched to a grid position"
            continue
        col, row = grid[j]
        label = f"p{col:02d}_{frame_row[row]:02d}"
        used.add(j)
        predicted = model.predict(centres[j : j + 1])[0]
        square_median = np.median([e.time_difference(names) for e in square_events], axis=0)
        for k, e in enumerate(square_events, 1):
            notes = [e.reason] if e.kind == "weak" else []
            unusual_row = shared_clock and counts_by_row[row] != args.columns
            if unusual_row:
                notes.append(f"row has {counts_by_row[row]} detected squares, expected {args.columns}")
            unmatched_position = shared_clock and matched_by_row[row] != args.columns
            if unmatched_position:
                notes.append(f"row has {matched_by_row[row]} matched squares, expected {args.columns}")
            shifted_row = row in shifted_rows
            if shifted_row:
                notes.append("other rows support a one-column shift")
            excessive_delay = [
                f"{b}-{a}"
                for (a, b), limit in delay_limits.items()
                if abs(e.onset_time[b] - e.onset_time[a]) * 1000 > limit
            ]
            if excessive_delay:
                notes.append("time difference exceeds board spacing limit for " + ", ".join(excessive_delay))
            if len(square_events) != args.taps:
                notes.append(f"square has {len(square_events)} taps")
            z = float(np.sqrt((((e.time_difference(names) - predicted) / model.sigma) ** 2).sum()))
            if z > 3:
                notes.append(f"time differences {z:.1f} standard deviations from the model")
            spread = float(np.abs(e.time_difference(names) - square_median).max())
            if len(square_events) > 1 and spread > TIME_DIFFERENCE_MATCH_MS:
                notes.append(f"time differences {spread:.2f} ms from the other taps of the square")
            if row in regrouped:
                notes.append("row regrouped after split tap pairs")
            if (
                z > 5
                or len(square_events) != args.taps
                or unusual_row
                or unmatched_position
                or shifted_row
                or excessive_delay
                or row in regrouped
            ):
                confidence = "low"
            elif z > 3 or e.kind == "weak" or (len(square_events) > 1 and spread > TIME_DIFFERENCE_MATCH_MS):
                confidence = "medium"
            else:
                confidence = "high"
            first_board = min(e.onset_time, key=e.onset_time.get)
            kept_rows.append(
                {
                    "label": label,
                    "tap": k,
                    **{f"onset_{b}": f"{e.onset[b]:.2f}" for b in names},
                    "host_time_s": f"{e.onset_time[first_board] - origin:.5f}",
                    **{
                        f"time_difference_{b}_A_ms": f"{(e.onset_time[b] - e.onset_time[names[0]]) * 1e3:.3f}"
                        for b in names[1:]
                    },
                    **{f"level_{b}_db": f"{e.level[b]:.1f}" for b in names},
                    **{f"accelerometer_{b}_db": f"{e.imu[b]:.1f}" for b in names},
                    "confidence": confidence,
                    "reason": "; ".join(notes),
                }
            )
            e.square = j
    skipped = [f"p{c:02d}_{frame_row[r]:02d}" for j, (c, r) in enumerate(grid) if j not in used]

    # Rejected events.
    rejected = []
    tap_times = np.array(sorted(e.time for e in events if e.square >= 0))
    for e in events:
        if e.square >= 0:
            continue
        before = tap_times[tap_times < e.time - MERGE_TOLERANCE_S]
        since = e.time - before[-1] if len(before) else np.inf
        levels = [e.level.get(b, np.nan) for b in names]
        lows = [e.low.get(b, np.nan) for b in names]
        imus = [e.imu.get(b, np.nan) for b in names]
        if e.reason:
            reason = e.reason
        elif e.time < first - REJECTION_PERIOD_PADDING_S or e.time > last + REJECTION_PERIOD_PADDING_S:
            reason = "outside the tapping period (walking, handling)"
        elif since < RHYTHM_MIN_S:
            reason = f"ringing or echo {since * 1e3:.0f} ms after a tap"
        elif shared_clock and len(e.onset) < len(names):
            reason = f"no refined onset on {len(names) - len(e.onset)} board(s)"
        elif not shared_clock and len(e.coarse) < len(names):
            reason = f"heard by {len(e.coarse)} board(s) only, {np.nanmax(levels):.0f} dB"
        elif np.nanmin(levels) >= WEAK_TAP_DB and np.nanmax(imus) < IMPACT_DB:
            reason = f"no accelerometer response ({np.nanmax(imus):.0f} dB): airborne sound (speech, click)"
        elif np.nanmax(lows) > np.nanmax(levels):
            reason = "low-frequency event without a tap (footstep, voice or table movement)"
        else:
            reason = f"weak event ({np.nanmin(levels):.0f} dB)"
        rejected.append(
            {
                "time_s": f"{e.time - origin:.4f}",
                "boards": "".join(sorted(e.coarse)),
                **{f"level_{b}_db": "" if np.isnan(x) else f"{x:.1f}" for b, x in zip(names, levels)},
                **{f"low_{b}_db": "" if np.isnan(x) else f"{x:.1f}" for b, x in zip(names, lows)},
                **{f"accelerometer_{b}_db": "" if np.isnan(x) else f"{x:.1f}" for b, x in zip(names, imus)},
                "reason": reason,
            }
        )

    output = args.output or args.session
    out = output / f"{args.label}_labels.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kept_rows[0]) if kept_rows else ["label", "tap"])
        w.writeheader()
        w.writerows(kept_rows)
    out_rejected = output / f"{args.label}_rejected.csv"
    with out_rejected.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rejected[0]) if rejected else ["time_s", "reason"])
        w.writeheader()
        w.writerows(rejected)

    counts: dict[str, int] = {}
    for r in kept_rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print(f"kept taps: {len(kept_rows)}, squares: {len(counts)}, skipped positions: {skipped}")
    print("squares with an unexpected number of taps:", {k: n for k, n in counts.items() if n != args.taps})
    print("confidence:", {c: sum(r["confidence"] == c for r in kept_rows) for c in ("high", "medium", "low")})
    reasons: dict[str, int] = {}
    for r in rejected:
        key = re.sub(r"-?\d[\d.]*", "N", r["reason"].split(" (")[0].split(",")[0])
        reasons[key] = reasons.get(key, 0) + 1
    print("rejected events:", reasons)
    precision(kept_rows, names)
    print(f"written: {out} and {out_rejected}")


def precision(rows: list[dict], names: list[str]) -> None:
    """Spread of the time differences between the taps of the same square (high confidence only)."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    for b in names[1:]:
        d = np.array(
            [
                float(rs[1][f"time_difference_{b}_A_ms"]) - float(rs[0][f"time_difference_{b}_A_ms"])
                for rs in by.values()
                if len(rs) == 2 and all(r["confidence"] == "high" for r in rs)
            ]
        )
        if not len(d):
            print(f"tap-to-tap difference of {b}-A in the same square: no complete high-confidence squares")
            continue
        mad = 1.4826 * np.median(np.abs(d - np.median(d)))
        print(
            f"tap-to-tap difference of {b}-{names[0]} in the same square ({len(d)} squares): "
            f"median |d| {np.median(np.abs(d)):.3f} ms, robust standard deviation {mad:.3f} ms "
            f"(one tap: {mad / np.sqrt(2):.3f} ms), 90th percentile |d| {np.percentile(np.abs(d), 90):.3f} ms"
        )


def verify_order(model, squares, features, match, grid, centres, args, check_shift=False) -> set[int]:
    """Check the column order of each row with two independent references.

    Model: the position model fitted on the other rows only. Neighbours: the mean time
    differences of the neighbouring rows (one row for the first and the last row), column by
    column, without a model. For each reference, the mean squared distance (in units of the
    model residual standard deviation) of the found order, of the same order shifted by one
    column to the left (-1) and to the right (+1), and of the reversed order. The found order
    is supported if its value is the smallest. Rank correlation: Spearman correlation of the
    first time difference with the column.
    """
    rows_of = np.where(match >= 0, grid[np.maximum(match, 0), 1], -1)
    table = {}
    for j in range(len(grid)):
        hit = np.flatnonzero(match == j)
        table[j] = features[hit[0]] if len(hit) else None
    print(
        "row  squares  taps  rank-corr | model: found   -1     +1   reversed | neighbours: found   -1     +1   reversed"
    )
    shifted_rows = set()
    for r in range(args.rows):
        idx = np.flatnonzero(rows_of == r)
        if len(idx) == 0:
            print(f"{r:3d}        0")
            continue
        other = (match >= 0) & (rows_of != r)
        if not other.any():
            print(f"{r:3d}  {len(idx):7d}  no other row to check the column order")
            continue
        m = PositionModel.__new__(PositionModel)
        m.__dict__.update(model.__dict__)
        m.fit(centres[match[other]], features[other])
        cols = grid[match[idx], 0]
        neighbours = [q for q in (r - 1, r + 1) if 0 <= q < args.rows]

        def reference(c, neighbours=neighbours):
            values = [table[q * args.columns + c] for q in neighbours if table[q * args.columns + c] is not None]
            return np.mean(values, axis=0) if values else None

        def cost(c, use_model, idx=idx, m=m, r=r, reference=reference):
            d = []
            for i, cc in zip(idx, c):
                if not 0 <= cc < args.columns:
                    continue
                ref = m.predict(centres[r * args.columns + cc][None])[0] if use_model else reference(cc)
                if ref is not None:
                    d.append((((features[i] - ref) / model.sigma) ** 2).sum())
            return float(np.mean(d)) if d else np.nan

        rho = np.corrcoef(np.argsort(np.argsort(cols)), np.argsort(np.argsort(features[idx, 0])))[0, 1]
        n_taps = sum(len(squares[i]) for i in idx)
        orders = (cols, cols - 1, cols + 1, args.columns - 1 - cols)
        a = "  ".join(f"{cost(c, True):5.2f}" for c in orders)
        b = "  ".join(f"{cost(c, False):5.2f}" for c in orders)
        print(f"{r:3d}  {len(idx):7d}  {n_taps:4d}  {rho:9.2f} | {a} | {b}")
        if check_shift:
            for shift in (-1, 1):
                shifted = cols + shift
                # Compare the same squares and require a neighbour reference for both columns.
                valid = np.array(
                    [
                        0 <= q < args.columns and reference(c) is not None and reference(q) is not None
                        for c, q in zip(cols, shifted)
                    ]
                )
                if valid.sum() < ROW_CONTEXT_SQUARES:
                    continue
                original = np.where(valid, cols, -1)
                alternative = np.where(valid, shifted, -1)
                if all(
                    cost(alternative, use_model) < COLUMN_SHIFT_COST_RATIO * cost(original, use_model)
                    for use_model in (True, False)
                ):
                    shifted_rows.add(r)
                    print(f"row {r}: both checks support a column shift of {shift:+d}")
    return shifted_rows


def geometry_check(boards: dict[str, Board], features, match, grid, args) -> None:
    """Fit the time differences with geometry only, for both directions of the rows.

    Model: (|p - X| - |p - R|) / v + o_X, with the board positions of --boards and three free
    parameters (v and one offset per board after the first). The row direction that gives
    the smaller residual agrees better with the board positions. A large difference shows
    that the board coordinates and the tap order use different directions of y.
    """
    names = list(boards)
    ok = match >= 0
    f = features[ok]
    col, row = grid[match[ok], 0], grid[match[ok], 1]
    ref = boards[names[0]].position
    for title, frame_row in (
        ("first tapped row at the smallest y", row),
        ("first tapped row at the largest y", args.rows - 1 - row),
    ):
        p = (np.column_stack([col, frame_row]) + 0.5) * args.pitch
        distance = {
            b: np.linalg.norm(p - boards[b].position, axis=1) - np.linalg.norm(p - ref, axis=1) for b in names[1:]
        }

        def residual(q, p=p, distance=distance):
            return np.concatenate([f[:, k] - (distance[b] * 10.0 / q[0] + q[1 + k]) for k, b in enumerate(names[1:])])

        best = least_squares(residual, x0=[700.0] + [0.0] * (len(names) - 1), loss="soft_l1", f_scale=0.3)
        rms = np.sqrt(np.mean(residual(best.x).reshape(len(names) - 1, -1) ** 2, axis=1))
        print(
            f"geometry only, {title}: speed {best.x[0]:.0f} m/s, rms residual "
            + ", ".join(f"{b}-{names[0]} {r:.3f} ms" for b, r in zip(names[1:], rms))
        )


def waveform_check(boards: dict[str, Board], squares, match, grid, args) -> None:
    """Compare the waveforms of each row with those of the previous row.

    Squares 10 cm apart give similar waveforms. For each pair of neighbouring rows, the
    similarity is the maximum of the normalised cross-correlation (lag +-1 ms) of the first
    30 ms after the onset, band 100 Hz to 1000 Hz, averaged over the boards and the taps. If
    the columns are correct, the same column (offset 0) is more similar than the next
    column on each side (offsets -1 and +1).
    """
    sos = butter(4, [100, 1000], "bp", fs=FS, output="sos")
    band = {b: sosfiltfilt(sos, boards[b].audio) for b in boards}
    lag, length = 16, 480
    windows = {}
    for square_events, j in zip(squares, match):
        if j < 0:
            continue
        segs = []
        for e in square_events:
            seg = {}
            for b in boards:
                n = int(e.onset[b])
                x = band[b][n - lag : n + length]
                seg[b] = x / (np.linalg.norm(x) + 1e-12)
            segs.append(seg)
        windows[j] = segs

    def similarity(p: int, q: int) -> float:
        values = []
        for sa in windows[p]:
            for sb in windows[q]:
                values.append(
                    np.mean(
                        [
                            np.abs(np.correlate(sa[b], sb[b], "full")[len(sa[b]) - 1 - lag : len(sa[b]) + lag]).max()
                            for b in boards
                        ]
                    )
                )
        return float(np.mean(values))

    print("waveform similarity with the previous row, by column offset:  -1      0     +1")
    for r in range(1, args.rows):
        result = []
        for offset in (-1, 0, 1):
            v = [
                similarity(r * args.columns + c, (r - 1) * args.columns + c + offset)
                for c in range(args.columns)
                if 0 <= c + offset < args.columns
                and r * args.columns + c in windows
                and (r - 1) * args.columns + c + offset in windows
            ]
            result.append(np.mean(v) if v else np.nan)
        print(f"  row {r} against row {r - 1}:" + " " * 32 + "  ".join(f"{v:.3f}" for v in result))


if __name__ == "__main__":
    main()
