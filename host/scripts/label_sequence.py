"""Assign each tap of one continuous take to its square.

In the take, the operator taps a grid of squares in a known order: row 0 (far edge) to the last
row, and in each row column 0 (left) to the last column. The operator taps each square a fixed
number of times (2 by default), then moves to the next square. This script finds the taps,
rejects the other events, and gives a square label p<column>_<row> to each tap.

    python scripts/label_sequence.py <session directory> <take label> \\
        [--boards "A=30,70 B=140,60 C=50,10"] [--columns 16] [--rows 8] [--taps 2] \\
        [--reverse-rows] [--output <directory>]

Input: the files <board>_<take label>_<stamp>.npz of all boards in the session directory
(fields: see `save_take` in scripts/record.py). The script does not change them.

Output, in the session directory (or in --output):

- <take label>_labels.csv: one row per kept tap. Columns: label, tap (1, 2, ... in the square),
  onset_<board> (refined onset, fractional sample index in the audio of that board),
  host_time_s (host time of the earliest onset, seconds from the start of the take),
  time_difference_<board>_A_ms (onset host time of the board minus the onset host time of board A),
  level_<board>_db (high-pass level), accelerometer_<board>_db (accelerometer peak), confidence (high,
  medium, low) and reason (empty for high confidence).
- <take label>_rejected.csv: one row per rejected event: time, boards that heard it, high-pass
  level, 20-200 Hz level and accelerometer peak of each board, and reason.

Method:

1. Time base. Each audio block has the host time when it arrived (`audio_host_time`). The
   transfer delay is never negative, so the script fits a line to the lower envelope of host
   time against sample index (5 % lowest residuals, iterated). In each tenth of the take, the
   lowest residual is within 0.12 ms of the line. A constant transfer delay that differs
   between boards stays in the time differences as a constant offset. The position model
   (step 6) fits this offset.
2. Candidate events. A zero-phase 300 Hz high-pass filter removes the low-frequency ringing of
   the table (below 200 Hz, for about 0.5 s after a tap, with weaker peaks every 0.13 s to
   0.26 s that an energy detector takes for new events). A candidate is a frame of 2 ms where the high-pass energy is 10 dB above
   the median floor and 8 dB above the minimum of the previous 60 ms. Of two candidates less
   than 0.15 s apart, the weaker is removed. Candidates of different boards less than 30 ms
   apart in host time are one event.
3. Features. For each board: peak high-pass level (dB above floor, first 20 ms), peak level
   of the 20-200 Hz band (dB above its floor; footsteps arrive through the legs and are low
   frequency), peak deviation of the accelerometer (dB above the noise of the 250 ms before)
   and a refined onset. The centre of an event is the median over the boards of the first
   frame, at most 30 ms after the coarse onset, within 10 dB of the maximum energy (the
   coarse onset can be a weak contact before the tap). The refined onset uses a causal
   300 Hz high-pass signal, searched +-15 ms around the centre. It is the first sample that
   exceeds 8 times the noise standard deviation (the 35 ms before the search window) and 5 %
   of the peak, and that is followed within 3 ms by 30 % of the peak. The second condition
   skips a weak contact just before the tap. Linear interpolation between samples gives a
   fraction of a sample.
4. Taps. An event is a strong tap if all boards heard it and its lowest board level is
   40 dB or more. An event is a weak tap if all boards heard it, its lowest board level is
   25 dB or more, the accelerometer of at least one board shows an impact (12 dB or more
   above its noise) and it is 0.25 s or more from all strong taps. In this take, all
   strong taps have an accelerometer peak of 12.6 dB or more, and the events of 25 dB to
   35 dB without a tap rhythm (speech, clicks) have 10.2 dB or less. Taps less than 0.6 s
   apart are in the same square.
5. Rows. A square starts a new row when the time difference B - A (median of its taps) is
   more than 1 ms larger than in the previous square: a row ends at the right edge (near B)
   and the next one starts at the left edge (near A). Rows with the expected number of squares
   give the first labels.
6. Position model. For each board X other than the first board R, the time difference is
   (|p - X| - |p - R|) / v + o_X + a polynomial of degree 2 in (x, y), fitted by least
   squares on the labelled squares (p: square centre, v: speed, o_X: offset). A dynamic
   programming alignment then matches the squares, in time order, to the grid positions, in
   tap order. The alignment can skip a position (penalty) or mark a square as extra
   (penalty). The cost of a match is the squared distance between the measured and predicted
   time differences, in units of the residual standard deviation. The fit and the alignment
   run three times. The first board must be the left board A and the second board must be the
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

Limitations:

- The order of the take is an assumption. The alignment detects a skipped or a repeated
  square only if the time differences of the neighbouring squares differ by more than the
  measurement spread. Two neighbouring squares in the same row differ by about 0.1 ms to
  0.4 ms, so a skipped square in the middle of a row is detected, but its exact position is
  less certain at the right edge, where the time differences change slowly.
- The offsets o_X include a constant difference of transfer delay between the boards, so
  the time differences are not pure propagation delays.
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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt, sosfiltfilt

from touchwood.sync import lower_envelope_fit

FS = 16_000
BLOCK = 256
HOP = 32  # samples per energy frame (2 ms)

CANDIDATE_ABOVE_FLOOR_DB = 10.0
CANDIDATE_RISE_DB = 8.0
CANDIDATE_LOOKBACK_S = 0.06
CANDIDATE_SUPPRESSION_S = 0.15
MERGE_TOLERANCE_S = 0.03
STRONG_TAP_DB = 40.0
WEAK_TAP_DB = 25.0
SAME_SQUARE_S = 0.6
RHYTHM_MIN_S = 0.25
TIME_DIFFERENCE_MATCH_MS = 0.5
IMPACT_DB = 12.0  # accelerometer peak above its noise: the event is an impact on the table
ROW_JUMP_MS = 1.0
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


def energy_db(x: np.ndarray, hop: int = HOP) -> np.ndarray:
    n = len(x) // hop
    return 10 * np.log10((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-9)


class Board:
    """Audio and IMU of one board, with the host time base."""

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

    def sample(self, t):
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

    def pick_onset(self, center: float) -> float:
        """Refined onset (fractional sample) near sample `center`, see step 3 of the module docstring."""
        c = round(center)
        lo = c - PICK_HALF_WINDOW
        if lo - PICK_NOISE < 0 or c + PICK_HALF_WINDOW + PICK_MAIN > len(self.causal):
            return float("nan")
        noise = self.causal[lo - PICK_NOISE : lo]
        mu, sd = noise.mean(), noise.std() + 1e-9
        w = np.abs(self.causal[lo : c + PICK_HALF_WINDOW + PICK_MAIN] - mu)
        peak = w[: 2 * PICK_HALF_WINDOW].max()
        threshold = max(PICK_NOISE_FACTOR * sd, PICK_PEAK_FRACTION * peak)
        # The first crossing followed within 3 ms by 30 % of the peak: a weak contact before
        # the tap does not reach this level and is skipped.
        for i in np.flatnonzero(w[: 2 * PICK_HALF_WINDOW] > threshold):
            if i > 0 and w[i : i + PICK_MAIN].max() >= 0.3 * peak:
                a0, a1 = w[i - 1], w[i]
                return float(lo + i - 1 + (threshold - a0) / (a1 - a0))
        return float("nan")


@dataclass
class Event:
    time: float  # host time of the earliest coarse onset (s)
    coarse: dict[str, int] = field(default_factory=dict)
    level: dict[str, float] = field(default_factory=dict)
    low: dict[str, float] = field(default_factory=dict)
    imu: dict[str, float] = field(default_factory=dict)
    onset: dict[str, float] = field(default_factory=dict)  # refined, fractional sample
    onset_time: dict[str, float] = field(default_factory=dict)  # host time of the refined onset
    kind: str = ""  # strong, weak, or empty (rejected)
    reason: str = ""
    square: int = -1

    @property
    def min_level(self) -> float:
        return min(self.level.values())

    def time_difference(self, boards: list[str]) -> np.ndarray:
        """Onset host time of each board after the first, minus that of the first board (ms)."""
        ref = self.onset_time[boards[0]]
        return np.array([(self.onset_time[b] - ref) * 1e3 for b in boards[1:]])


def find_events(boards: dict[str, Board]) -> list[Event]:
    found = []
    for name, board in boards.items():
        onsets, peaks = board.candidates()
        for n, p in zip(onsets, peaks):
            found.append((float(board.host_time(n)), name, int(n), float(p)))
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
        center = float(np.median([boards[b].host_time(boards[b].main_rise(n)) for b, n in e.coarse.items()]))
        for name, board in boards.items():
            n = board.sample(center)
            if 2000 < n < len(board.audio) - 2000:
                e.level[name], e.low[name] = board.levels(int(n))
                e.imu[name] = board.imu_level(n)
        if all(b in e.coarse for b in boards):
            for name, board in boards.items():
                e.onset[name] = board.pick_onset(board.sample(center))
                e.onset_time[name] = float(board.host_time(e.onset[name]))
    return events


def group_squares(taps: list[Event]) -> list[list[Event]]:
    squares: list[list[Event]] = []
    for e in taps:
        if squares and e.time - squares[-1][-1].time < SAME_SQUARE_S:
            squares[-1].append(e)
        else:
            squares.append([e])
    return squares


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


def align(features: np.ndarray, predicted: np.ndarray, sigma: np.ndarray):
    """Match squares (time order) to grid positions (tap order) with skips and extras.

    Returns, for each square, the index of its grid position or -1 (extra square), and the
    match cost of each square.
    """
    n, m = len(features), len(predicted)
    cost = (((features[:, None, :] - predicted[None, :, :]) / sigma) ** 2).sum(axis=2)
    total = np.full((n + 1, m + 1), np.inf)
    step = np.zeros((n + 1, m + 1), int)  # 1 match, 2 extra square, 3 skipped position
    total[0, :] = SKIP_PENALTY * np.arange(m + 1)
    total[:, 0] = EXTRA_PENALTY * np.arange(n + 1)
    step[0, 1:], step[1:, 0] = 3, 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (
                total[i - 1, j - 1] + cost[i - 1, j - 1],
                total[i - 1, j] + EXTRA_PENALTY,
                total[i, j - 1] + SKIP_PENALTY,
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


def main() -> None:
    argument_parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    argument_parser.add_argument("session", type=Path)
    argument_parser.add_argument("label")
    argument_parser.add_argument("--boards", default="A=30,70 B=140,60 C=50,10", help="board positions in cm")
    argument_parser.add_argument("--columns", type=int, default=16)
    argument_parser.add_argument("--rows", type=int, default=8)
    argument_parser.add_argument("--taps", type=int, default=2, help="taps per square")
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
    origin = min(float(b.host_time(0)) for b in boards.values())
    for b in boards.values():
        print(
            f"board {b.name}: {len(b.audio) / FS:.1f} s, clock {1 / b.host_fit[0]:.2f} Hz, "
            f"median host-time residual above the envelope {b.host_floor_ms:.3f} ms"
        )

    events = find_events(boards)
    complete = [e for e in events if len(e.onset) == len(names) and not np.isnan(list(e.onset.values())).any()]
    strong = [e for e in complete if e.min_level >= STRONG_TAP_DB]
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
    squares = group_squares(taps)
    features = np.array(
        [np.median([e.time_difference(names) for e in square_events], axis=0) for square_events in squares]
    )

    # First labels: rows from the jumps of the first time difference, complete rows only.
    # grid: (column, tapped row) in tap order. Labels and centres use the row of the board frame.
    grid = np.array([(c, r) for r in range(args.rows) for c in range(args.columns)])
    frame_row = np.arange(args.rows)[::-1] if args.reverse_rows else np.arange(args.rows)
    centres = (np.column_stack([grid[:, 0], frame_row[grid[:, 1]]]) + 0.5) * args.pitch
    starts = (
        [0] + [i for i in range(1, len(squares)) if features[i, 0] - features[i - 1, 0] > ROW_JUMP_MS] + [len(squares)]
    )
    row_sizes = np.diff(starts)
    print(
        f"squares: {len(squares)}; rows from the time-difference jumps: {len(row_sizes)}, squares per row: {row_sizes.tolist()}"
    )
    match = np.full(len(squares), -1)
    if len(row_sizes) == args.rows:
        for r, (a, b) in enumerate(itertools.pairwise(starts)):
            if b - a == args.columns:
                match[a:b] = r * args.columns + np.arange(args.columns)
    if (match < 0).all():
        raise SystemExit("no complete row: cannot fit the position model")
    model = PositionModel(boards, args.columns, args.rows, args.pitch)
    for _ in range(3):
        ok = match >= 0
        model.fit(centres[match[ok]], features[ok])
        match, cost = align(features, model.predict(centres), model.sigma)
    print(
        "position model: fitted speed is not a physical result; residual standard deviation "
        + ", ".join(f"{b}-{names[0]} {s:.3f} ms" for b, s in zip(names[1:], model.sigma))
    )
    verify_order(model, squares, features, match, grid, centres, args)
    geometry_check(boards, features, match, grid, args)
    waveform_check(boards, squares, match, grid, args)

    # Labels and confidence.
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
            if len(square_events) != args.taps:
                notes.append(f"square has {len(square_events)} taps")
            z = float(np.sqrt((((e.time_difference(names) - predicted) / model.sigma) ** 2).sum()))
            if z > 3:
                notes.append(f"time differences {z:.1f} standard deviations from the model")
            spread = float(np.abs(e.time_difference(names) - square_median).max())
            if len(square_events) > 1 and spread > TIME_DIFFERENCE_MATCH_MS:
                notes.append(f"time differences {spread:.2f} ms from the other taps of the square")
            if z > 5 or len(square_events) != args.taps:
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
        elif len(e.coarse) < len(names):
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


def verify_order(model, squares, features, match, grid, centres, args) -> None:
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
    for r in range(args.rows):
        idx = np.flatnonzero(rows_of == r)
        if len(idx) == 0:
            print(f"{r:3d}        0")
            continue
        other = (match >= 0) & (rows_of != r)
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
            return float(np.mean(d))

        rho = np.corrcoef(np.argsort(np.argsort(cols)), np.argsort(np.argsort(features[idx, 0])))[0, 1]
        n_taps = sum(len(squares[i]) for i in idx)
        orders = (cols, cols - 1, cols + 1, args.columns - 1 - cols)
        a = "  ".join(f"{cost(c, True):5.2f}" for c in orders)
        b = "  ".join(f"{cost(c, False):5.2f}" for c in orders)
        print(f"{r:3d}  {len(idx):7d}  {n_taps:4d}  {rho:9.2f} | {a} | {b}")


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
            result.append(np.mean(v))
        print(f"  row {r} against row {r - 1}:" + " " * 32 + "  ".join(f"{v:.3f}" for v in result))


if __name__ == "__main__":
    main()
