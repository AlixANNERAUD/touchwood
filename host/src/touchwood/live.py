"""Live tap detection and features from the streams of the `acquisition` boards.

The offline pipeline (`dataset.load_recordings`) cuts the windows of a tap from a complete take. This
module does the same from a stream that grows block by block. It reuses the code of the offline
pipeline: `taps.detect_onsets`, `taps.pick_onset`, `sync.fit_clock` and `features.audio_features`.

Data flow of `LiveEngine.ingest`:

1. A `Chunk` holds the frames that one board sent since the last call. `BoardStream` appends them to
   rings of the newest 12 s: audio, the causal 300 Hz high-pass signal, the energy of the 4th-order
   high-pass signal in frames of 2 ms, the IMU, and the metadata of each block.
2. Detector, as in "Tap detection" of `RESULTS.md`: `detect_onsets` (15 dB, no refractory period) on the
   last 10 s of each board gives the rising edges. The microphone level of an edge is the peak of the
   high-pass energy from 6 ms before to 20 ms after the edge, in dB above the median of the last 10 s.
3. Edges of different boards less than 30 ms apart form an event. The event is a tap if its highest
   microphone level is at least `GATE_MICROPHONE_DB` (40 dB) and the previous tap is at least 0.25 s
   older. The gate applies before the refractory period (the offline measurement applies it after).
4. The centre of the event is the median over the detecting boards of the first frame within 10 dB of
   the maximum of the high-pass energy (`label_sequence.py`: `Board.main_rise`), on the shared clock.
   Each board then picks its onset with `taps.pick_onset` in a window of 6 ms around the centre. A
   retry at 5 noise deviations and a window of 15 ms follow if the pick fails (as in
   `label_sequence.py`, shared clock).
5. The windows (800 audio samples from 80 samples before the onset, 100 IMU samples from 4 samples
   before) and the handcrafted features are cut exactly as `dataset.load_recordings` does.

Clocks. `fit_clock` and `align` fit the shared USB frame clock on the newest 12 s of each board (the
offline pipeline fits a whole take). The origin of the shared clock changes at every fit, so a
shared time is valid only inside the fit that produced it. The engine therefore computes the centre,
the onsets and the times of one tap with one fit. A board is ready only after 2 s of audio and 8 sync
frames, so a board without sync frames never takes part. If every ready board has sync frames but the fits
are not reliable or the boards do not align (`sync.usable`), all boards use the host arrival times
(`time_source` `host_arrival_time`). The accuracy of the time differences is then much lower.

Limits:

- The windows of the fit and of the median are the newest 10 to 12 s. The offline pipeline uses the
  whole take, so the onsets and times differ slightly (measured in `tests/test_live.py`).
- A gap in the block numbers, a jump of the hardware block index (microphone overrun) or an IMU gap
  empties the buffers of the board. A tap in the lost part is lost.
- The engine needs 2 s of audio on a board before it detects a tap on it.
"""

from __future__ import annotations

import heapq
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from .board import HOP
from .dataset import IMU_PRE, PRE
from .features import AUDIO_LEN, IMU_LEN, audio_features, imu_features
from .sync import BLOCK, FS, align, fit_clock, lower_envelope_fit, usable
from .taps import HIGH_PASS_HZ, PICK_HALF_WINDOW, PICK_NOISE, PICK_NOISE_FACTOR, frame_power, pick_onset

GATE_MICROPHONE_DB = 40.0  # an event is a tap if one board reaches this level ("Tap detection")
DETECTOR_THRESHOLD_DB = 15.0  # `detect_onsets` default
REFRACTORY_S = 0.25  # `detect_onsets` default
MERGE_TOLERANCE_S = 0.03  # edges of different boards within this time are one event
KEEP_S = 12.0  # history of the rings
DETECT_S = 10.0  # span of the median floors and of the detector
WARMUP_S = 2.0  # audio that a board needs before it can detect
DETECT_FRAMES = int(DETECT_S * FS) // HOP
ALIVE_S = 1.0  # a board with no data for this long is lost
SETTLE_S = 0.09  # time after the first edge before the event is complete (30 ms merge + 45 ms window + margin)
EVENT_WAIT_S = 0.6  # longest wait for the slowest board before an event is judged
FINISH_WAIT_S = 0.4  # longest wait for the windows of a judged tap
REFIT_S = 2.0  # age of the clock fits that triggers a new fit
LEVEL_BEFORE_FRAMES = 3  # `BoardTake.levels`: frames before the edge
LEVEL_AFTER_FRAMES = 10  # ... and after it
MAIN_RISE_FRAMES = 15  # `Board.main_rise`: frames after the edge
MAIN_RISE_DROP_DB = 10.0
SHARED_PICK_HALF_WINDOW = 96  # 6 ms
SHARED_PICK_NOISE_FACTOR = 5.0
IMU_KEEP = 16384
KEEP_BLOCKS = int(KEEP_S * FS / BLOCK)
FILTER_ORDER_ENERGY = 4  # `board.BoardTake`: the level uses a 4th-order high-pass
FILTER_ORDER_PICK = 2  # `taps.causal_high_pass`
AUDIO_NEEDED_AFTER_ONSET = AUDIO_LEN - PRE  # samples after the onset in the audio window


def wrap_difference(values: np.ndarray, reference: float) -> np.ndarray:
    """Difference `values - reference` of 32-bit microsecond counters, in (-2^31, 2^31]."""
    return (np.asarray(values, dtype=np.int64) - int(reference) + 2**31) % 2**32 - 2**31


@dataclass
class Chunk:
    """The frames that one board sent since the last call, in arrival order.

    `audio` holds `len(seq)` whole blocks. The three arrays of the sync frames, the IMU frames and the
    blocks are in arrival order. `host_time` is the host arrival time of each block, in seconds, on one
    monotonic clock shared by all boards.
    """

    audio: np.ndarray = field(default_factory=lambda: np.empty(0, np.int16))
    seq: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    audio_timestamp: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    host_time: np.ndarray = field(default_factory=lambda: np.empty(0, np.float64))
    imu: np.ndarray = field(default_factory=lambda: np.empty((0, 6), np.int16))
    imu_frame_seq: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    imu_frame_len: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    imu_frame_timestamp: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    imu_frame_overrun: np.ndarray = field(default_factory=lambda: np.empty(0, bool))
    sync_seq: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    sync_block: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    sync_end_ticks: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    sync_frame: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint16))
    sync_sof_ticks: np.ndarray = field(default_factory=lambda: np.empty(0, np.uint32))
    info: str = ""

    def __bool__(self) -> bool:
        return bool(len(self.seq) or len(self.imu_frame_seq) or len(self.sync_seq))


class Ring:
    """The newest samples of a stream, addressed by absolute sample number.

    `start` is the number of the first stored sample. A drop keeps `start` a multiple of `align`.
    """

    def __init__(self, keep: int, dtype, width: int | None = None, align: int = 1):
        self.keep, self.align = keep, align
        shape = (2 * keep,) if width is None else (2 * keep, width)
        self.data = np.empty(shape, dtype)
        self.start = 0
        self.n = 0

    @property
    def end(self) -> int:
        return self.start + self.n

    def clear(self, start: int) -> None:
        self.start, self.n = int(start), 0

    def append(self, values: np.ndarray) -> None:
        """Add samples at the end. The ring keeps the newest `keep` samples, or more until the next drop.

        An input of more than `keep` samples replaces the content: the ring then holds only its newest
        samples, and `start` stays a multiple of `align`.
        """
        values = np.asarray(values)
        if len(values) > self.keep:
            first = -(-(self.end + len(values) - self.keep) // self.align) * self.align  # first stored sample
            self.start, self.n = self.end, 0
            values = values[first - self.start :]
            self.start = first
        if self.n + len(values) > len(self.data):
            drop = (self.n + len(values) - self.keep) // self.align * self.align
            drop = max(0, min(drop, self.n))
            self.data[: self.n - drop] = self.data[drop : self.n]
            self.start += drop
            self.n -= drop
        self.data[self.n : self.n + len(values)] = values
        self.n += len(values)

    def view(self) -> np.ndarray:
        return self.data[: self.n]

    def get(self, first: int, stop: int) -> np.ndarray:
        """Samples `first` to `stop - 1` (absolute numbers). The range must lie inside the ring."""
        return self.data[first - self.start : stop - self.start]


@dataclass
class BoardTime:
    """Linear maps of one board: sample number to the selected clock, to host time and to board time."""

    ref: float  # sample number of the origin
    ms: float  # selected clock (ms) at the origin
    ms_per_sample: float
    host: float  # host time (s) at the origin
    host_per_sample: float
    block_ref: float = 0.0  # origin of the board-time fits (sample number, centred)
    block_us: float = 0.0
    audio_us_per_sample: float = 0.0
    imu_ref: float = 0.0
    imu_us: float = 0.0
    imu_us_per_sample: float = 0.0

    def time(self, sample) -> np.ndarray:
        return self.ms + self.ms_per_sample * (np.asarray(sample, dtype=np.float64) - self.ref)

    def sample(self, ms) -> np.ndarray:
        return self.ref + (np.asarray(ms, dtype=np.float64) - self.ms) / self.ms_per_sample

    def host_time(self, sample) -> np.ndarray:
        return self.host + self.host_per_sample * (np.asarray(sample, dtype=np.float64) - self.ref)

    def imu_index(self, sample: float) -> float | None:
        """IMU sample number at an audio sample number, through the board clock (None without IMU fit)."""
        if not self.imu_us_per_sample:
            return None
        target = self.block_us + self.audio_us_per_sample * (sample - self.block_ref)
        return self.imu_ref + (target - self.imu_us) / self.imu_us_per_sample


@dataclass
class Timebase:
    """The clock fits of all boards at one moment. `source` is `sync_frames` or `host_arrival_time`."""

    boards: dict[str, BoardTime]
    source: str
    made: float  # engine time of the fit
    reasons: list[str] = field(default_factory=list)


class BoardStream:
    """The newest 12 s of one board, with the detector state.

    The filters run in batches (`sync_filters`), when an edge needs its level or an event needs the
    onset picker. A batch continues the filter states, so the result does not depend on the batch sizes.
    """

    def __init__(self, name: str):
        self.name = name
        self.info = ""
        self.sos_energy = butter(FILTER_ORDER_ENERGY, HIGH_PASS_HZ, "highpass", fs=FS, output="sos")
        self.sos_pick = butter(FILTER_ORDER_PICK, HIGH_PASS_HZ, "highpass", fs=FS, output="sos")
        self.audio = Ring(int(KEEP_S * FS), np.int16, align=HOP)
        self.broadband = Ring(int(KEEP_S * FS) // HOP, np.float64)  # energy of each 2 ms frame, dB
        self.pick = Ring(int(KEEP_S * FS), np.float64, align=HOP)  # causal high-pass signal
        self.energy = Ring(int(KEEP_S * FS) // HOP, np.float64)  # high-pass energy of each 2 ms frame, dB
        self.block_us = Ring(KEEP_BLOCKS, np.uint32)  # board time at the end of each block
        self.block_host = Ring(KEEP_BLOCKS, np.float64)
        self.imu = Ring(IMU_KEEP, np.int16, width=6)
        self.imu_frames: deque = deque(maxlen=4096)  # (last sample number, board time us)
        self.sync: deque = deque(maxlen=KEEP_BLOCKS + 64)  # (seq, block, end ticks, frame, sof ticks)
        self.origin_seq: int | None = None
        self.expected_seq: int | None = None
        self.sync_offset: int | None = None
        self.imu_expected: int | None = None
        self.last_data = -np.inf  # engine time of the last block
        self.resets: list[str] = []
        self.edges: deque = deque()  # sample numbers of the edges that wait for their level
        self.detections: list[tuple[int, float]] = []  # (sample number, level in dB) of the new edges
        self._checked = 0  # first frame that the edge search has not seen
        self._filtered = 0  # first sample that the filters have not seen
        self._states = None
        self._dc: float | None = None

    # --- state

    @property
    def has_imu(self) -> bool:
        fields = dict(item.split("=", 1) for item in self.info.split("; ") if "=" in item)
        return int(fields.get("imu_fs", "0")) > 0 if fields else self.imu.n > 0

    def _restart(self, sample: int) -> None:
        """Empty the rings of the audio side. Counting continues at `sample`, so that times stay on one axis."""
        self.audio.clear(sample)
        self.pick.clear(sample)
        self.broadband.clear(sample // HOP)
        self.energy.clear(sample // HOP)
        self.block_us.clear(sample // BLOCK)
        self.block_host.clear(sample // BLOCK)
        self.sync.clear()
        self.sync_offset = None
        self.edges.clear()
        self.detections.clear()
        self._checked = sample // HOP
        self._filtered = sample
        self._states = None
        self._dc = None

    def reset(self, reason: str, next_sample: int) -> None:
        self.resets.append(reason)
        self._restart(next_sample)

    def skip_detection(self) -> None:
        """Ignore the audio so far. A board that is not ready must not report old taps when it becomes ready."""
        self._checked = max(self._checked, self.broadband.end)
        self.edges.clear()
        self.detections.clear()

    def warm(self) -> bool:
        return self.audio.n >= WARMUP_S * FS and len(self.sync) >= 8

    # --- ingestion

    def ingest(self, chunk: Chunk, now: float) -> None:
        if chunk.info:
            self.info = chunk.info
        if len(chunk.seq):
            self._ingest_audio(chunk, now)
        self._ingest_sync(chunk)
        if len(chunk.imu_frame_seq):
            self._ingest_imu(chunk)

    def _ingest_audio(self, chunk: Chunk, now: float) -> None:
        seq = chunk.seq.astype(np.int64)
        if len(chunk.audio) != BLOCK * len(seq):
            raise ValueError(f"board {self.name}: the audio of a chunk must be whole blocks")
        breaks = np.flatnonzero(np.diff(seq) != 1) + 1
        for first, stop in zip([0, *breaks], [*breaks, len(seq)]):
            self._append_blocks(
                seq[first:stop],
                chunk.audio[BLOCK * first : BLOCK * stop],
                chunk.audio_timestamp[first:stop],
                chunk.host_time[first:stop],
            )
        self.last_data = now

    def _append_blocks(self, seq, audio, timestamps, host) -> None:
        if self.origin_seq is None:
            self.origin_seq = int(seq[0])
            self._restart(0)
        sample = (int(seq[0]) - self.origin_seq) * BLOCK
        if self.expected_seq is not None and int(seq[0]) != self.expected_seq:
            self.reset(f"gap in the block numbers ({self.expected_seq} to {int(seq[0])})", sample)
        elif self.audio.n == 0 and self.audio.start != sample:
            self._restart(sample)
        self.expected_seq = int(seq[-1]) + 1
        x = np.asarray(audio, dtype=np.int16)
        if self._dc is None:
            self._dc = float(np.median(x[:BLOCK]))
        self.audio.append(x)
        self.broadband.append(10 * np.log10(frame_power(x.astype(np.float64) - self._dc, HOP) + 1e-9))
        self.block_us.append(np.asarray(timestamps, dtype=np.uint32))
        self.block_host.append(np.asarray(host, dtype=np.float64))

    def _ingest_sync(self, chunk: Chunk) -> None:
        for values in zip(
            chunk.sync_seq, chunk.sync_block, chunk.sync_end_ticks, chunk.sync_frame, chunk.sync_sof_ticks
        ):
            seq, block = int(values[0]), int(values[1])
            offset = block - seq
            if self.sync_offset is not None and offset != self.sync_offset:
                # Blocks were lost to a microphone overrun. The sequence numbers do not show it.
                self.reset("microphone overrun", self.audio.end)
            self.sync_offset = offset if self.sync_offset is None else self.sync_offset
            self.sync.append(tuple(int(v) for v in values))

    def _ingest_imu(self, chunk: Chunk) -> None:
        lengths = chunk.imu_frame_len.astype(np.int64)
        edges = np.concatenate(([0], np.cumsum(lengths)))
        for k in range(len(lengths)):
            first = int(chunk.imu_frame_seq[k])
            samples = chunk.imu[edges[k] : edges[k + 1]]
            overrun = bool(chunk.imu_frame_overrun[k])
            if self.imu_expected is None or first != self.imu_expected or overrun:
                if self.imu_expected is not None:
                    self.resets.append("IMU FIFO overrun" if overrun else "gap in the IMU samples")
                self.imu.clear(first)
                self.imu_frames.clear()
            self.imu.append(samples)
            self.imu_frames.append((first + len(samples) - 1, int(chunk.imu_frame_timestamp[k])))
            self.imu_expected = first + len(samples)

    def sync_filters(self) -> None:
        """Filter the samples that arrived since the last call: the causal high-pass signal and its energy."""
        start, end = max(self._filtered, self.audio.start), self.audio.end
        if end <= start:
            return
        if start != self._filtered or self._states is None:  # the first batch, or samples were dropped
            self._states = (np.zeros((self.sos_pick.shape[0], 2)), np.zeros((self.sos_energy.shape[0], 2)))
            if start != self._filtered:
                self.pick.clear(start)
                self.energy.clear(start // HOP)
        centred = self.audio.get(start, end).astype(np.float64) - self._dc
        pick, state_pick = sosfilt(self.sos_pick, centred, zi=self._states[0])
        energy, state_energy = sosfilt(self.sos_energy, centred, zi=self._states[1])
        self._states = (state_pick, state_energy)
        self.pick.append(pick)
        self.energy.append(10 * np.log10(frame_power(energy, HOP) + 1e-9))
        self._filtered = end

    # --- detector

    def detect(self) -> None:
        """Find the rising edges in the new frames, then give a level to the edges that are old enough.

        An edge is a frame more than `DETECTOR_THRESHOLD_DB` above the median of the last `DETECT_S` seconds,
        after a frame that is not. This is `taps.detect_onsets` without its refractory period, with
        the median at the time of the frame instead of the median of the whole recording.
        """
        view, end = self.broadband.view(), self.broadband.end
        first = max(self._checked, self.broadband.start + 1)
        if self.audio.n >= WARMUP_S * FS and end > first:
            floor = np.median(view[-DETECT_FRAMES:])
            above = view > floor + DETECTOR_THRESHOLD_DB
            offset = self.broadband.start
            rising = above[first - offset : end - offset] & ~above[first - offset - 1 : end - offset - 1]
            self.edges.extend(int(first + i) * HOP for i in np.flatnonzero(rising))
        self._checked = max(self._checked, end)
        while self.edges and self.edges[0] // HOP + LEVEL_AFTER_FRAMES < self.audio.end // HOP:
            self.sync_filters()
            frame = self.edges.popleft() // HOP
            if frame - LEVEL_BEFORE_FRAMES < self.energy.start:
                continue
            recent = self.energy.get(max(self.energy.start, self.energy.end - DETECT_FRAMES), self.energy.end)
            level = float(
                self.energy.get(frame - LEVEL_BEFORE_FRAMES, frame + LEVEL_AFTER_FRAMES).max() - np.median(recent)
            )
            self.detections.append((frame * HOP, level))

    # --- clock fits

    def fit(self) -> tuple[np.ndarray, dict] | None:
        """The arrays that `fit_clock` and the board-time fits need, or None before 20 blocks."""
        n = self.block_us.n
        if n < 20 or len(self.sync) == 0:
            return None
        first_block = self.block_us.start
        seq = np.arange(first_block, first_block + n, dtype=np.int64) + int(self.origin_seq)
        return seq, {"first_block": first_block, "n": n}

    def end_host(self, tb: BoardTime) -> float:
        return float(tb.host_time(self.audio.end))


@dataclass
class BoardTap:
    """What one board contributes to a tap."""

    onset: float  # sample number of the onset on the stream of this board (fractional)
    time_ms: float  # onset time on the selected clock
    audio_window: np.ndarray  # AUDIO_LEN samples from PRE before the onset
    audio: np.ndarray  # audio features
    imu_window: np.ndarray | None  # IMU_LEN samples from IMU_PRE before the audio onset
    imu: np.ndarray | None
    level_db: float  # level of the detection on this board, NaN when the board had no edge


@dataclass
class Tap:
    """One detected tap, with the features of every board that heard it."""

    boards: dict[str, BoardTap]
    host_time: float  # mean host time of the onsets (s)
    arrival: float  # host arrival time of the first block that holds an onset (s)
    ready: float  # engine time when the last needed data had arrived (s)
    compute_s: float  # time spent in the engine for this tap
    source: str
    level_db: float  # highest microphone level of the event
    lost: tuple[str, ...]  # boards that the tap lacks
    number: int = 0

    @property
    def wait_s(self) -> float:
        """Time from the arrival of the onset to the arrival of the last data that the tap needed."""
        return self.ready - self.arrival


@dataclass
class Event:
    first_host: float
    detections: dict[str, tuple[int, float]]
    created: float
    judged: bool = False
    judged_at: float = 0.0
    usable: tuple[str, ...] = ()


class LiveEngine:
    """Taps from the chunks of several boards. See the module documentation.

    `ingest(chunks, now)` takes the new frames of each board and returns the taps that became complete.
    `now` is a clock in seconds that must have the scale of `Chunk.host_time`. Call `poll(now)` without
    data to let the waiting events expire.
    """

    def __init__(self, boards: tuple[str, ...], gate_db: float = GATE_MICROPHONE_DB, use_imu: bool = True):
        self.names = tuple(boards)
        self.gate_db = gate_db
        self.use_imu = use_imu
        self.streams = {name: BoardStream(name) for name in self.names}
        self.timebase: Timebase | None = None
        self.events: list[Event] = []
        self.notes: list[str] = []
        self.counts = {"edges": 0, "events": 0, "below_gate": 0, "refractory": 0, "incomplete": 0, "taps": 0}
        self.last_tap_host = -np.inf
        self._compute = 0.0

    # --- boards

    def restart_board(self, name: str) -> None:
        """Forget the stream of a board that reconnected (new counters, new clock)."""
        self.streams[name] = BoardStream(name)
        self.timebase = None
        self.notes.append(f"board {name}: new stream")

    def reset_all(self) -> None:
        for name in self.names:
            self.streams[name] = BoardStream(name)
        self.timebase = None
        self.events.clear()
        self.last_tap_host = -np.inf

    def alive(self, name: str, now: float) -> bool:
        return now - self.streams[name].last_data <= ALIVE_S

    def usable_boards(self, now: float) -> tuple[str, ...]:
        return tuple(n for n in self.names if self.alive(n, now) and self.streams[n].warm())

    def status(self, now: float) -> dict[str, str]:
        out = {}
        for name, stream in self.streams.items():
            if stream.last_data == -np.inf:
                out[name] = "no data"
            elif not self.alive(name, now):
                out[name] = "lost"
            elif not stream.warm():
                out[name] = "warming up"
            elif self.use_imu and stream.imu.n == 0:
                out[name] = "no IMU"
            else:
                out[name] = "ok"
        return out

    # --- clocks

    def _timebase(self, now: float, boards: tuple[str, ...], force: bool = False) -> Timebase | None:
        old = self.timebase
        if old is not None and not force and now - old.made < REFIT_S and set(boards) <= set(old.boards):
            return old
        fits = {}
        clocks = {}
        for name in boards:
            stream = self.streams[name]
            info = stream.fit()
            if info is None:
                return old if old is not None and set(boards) <= set(old.boards) else None
            seq, meta = info
            sync = np.asarray([row for row in stream.sync if row[0] >= seq[0]], dtype=np.int64).reshape(-1, 5)
            if len(sync):
                clocks[name] = fit_clock(
                    seq,
                    sync[:, 0],
                    sync[:, 2],
                    sync[:, 3],
                    sync[:, 4],
                    stream.block_host.view(),
                    sync[:, 1],
                )
            fits[name] = meta
        reasons: list[str] = []
        shared = len(clocks) == len(boards) and all(c is not None for c in clocks.values())
        if shared:
            reasons = usable(clocks, align(clocks))
            reasons += [f"board {n}: {w}" for n, c in clocks.items() for w in c.warnings if "lost" in w]
            shared = not reasons
        times = {}
        for name in boards:
            stream = self.streams[name]
            meta = fits[name]
            first = meta["first_block"] * BLOCK
            ends = (np.arange(meta["n"]) + meta["first_block"] + 1) * BLOCK
            hosts = stream.block_host.view()
            slope, intercept, _ = lower_envelope_fit(ends.astype(float), hosts)
            ref = float(stream.audio.end)
            if shared:
                at = clocks[name].frames(np.array([0.0, float(ref - first)]))
                ms, rate = float(at[1]), float(at[1] - at[0]) / (ref - first)
            else:
                ms, rate = (slope * ref + intercept) * 1000.0, slope * 1000.0
            entry = BoardTime(ref, ms, rate, slope * ref + intercept, slope)
            # Board-time fits for the IMU window (centred, as `dataset.load_recordings` fits the whole take).
            us = stream.block_us.view().astype(np.int64)
            relative = np.concatenate(([0], np.cumsum(wrap_difference(us[1:] - us[:-1], 0))))
            ref_us = int(us[0])
            centre = float(ends.mean())
            coefficients = np.polyfit(ends - centre, relative.astype(float), 1)
            entry.block_ref, entry.audio_us_per_sample = centre, float(coefficients[0])
            entry.block_us = float(coefficients[1]) + ref_us
            if len(stream.imu_frames) >= 8 and stream.imu.n:
                frames = np.asarray(stream.imu_frames, dtype=np.int64)
                keep = frames[:, 0] >= stream.imu.start
                frames = frames[keep] if keep.sum() >= 8 else frames
                imu_us = wrap_difference(frames[:, 1], ref_us).astype(float)
                imu_centre = float(frames[:, 0].mean())
                imu_coefficients = np.polyfit(frames[:, 0] - imu_centre, imu_us, 1)
                if imu_coefficients[0] > 0:
                    entry.imu_ref, entry.imu_us_per_sample = imu_centre, float(imu_coefficients[0])
                    entry.imu_us = float(imu_coefficients[1]) + ref_us
            times[name] = entry
        source = "sync_frames" if shared else "host_arrival_time"
        self.timebase = Timebase(times, source, now, reasons)
        return self.timebase

    # --- processing

    def ingest(self, chunks: dict[str, Chunk], now: float) -> list[Tap]:
        started = time.perf_counter()
        for name, chunk in chunks.items():
            if name in self.streams and chunk:
                stream = self.streams[name]
                before = len(stream.resets)
                stream.ingest(chunk, now)
                self.notes.extend(f"board {name}: {r}, buffers emptied" for r in stream.resets[before:])
        self._compute += time.perf_counter() - started
        return self.poll(now)

    def poll(self, now: float) -> list[Tap]:
        started = time.perf_counter()
        usable_boards = self.usable_boards(now)
        taps: list[Tap] = []
        for name in self.names:
            if name not in usable_boards:
                self.streams[name].skip_detection()
        if len(usable_boards) >= 2:
            for name in usable_boards:
                self.streams[name].detect()
            tb = self._timebase(now, usable_boards)
            if tb is not None:
                self._collect(usable_boards, tb, now)
                taps = self._advance(usable_boards, now)
        else:
            self.events.clear()
            for stream in self.streams.values():
                stream.skip_detection()
        elapsed = self._compute + time.perf_counter() - started
        self._compute = 0.0
        for tap in taps:
            tap.compute_s = elapsed / len(taps)
        return taps

    def _collect(self, boards: tuple[str, ...], tb: Timebase, now: float) -> None:
        found = []
        for name in boards:
            stream = self.streams[name]
            for sample, level in stream.detections:
                found.append((float(tb.boards[name].host_time(sample)), name, sample, level))
            stream.detections.clear()
        found.sort()
        for host, name, sample, level in found:
            self.counts["edges"] += 1
            event = next(
                (e for e in reversed(self.events) if not e.judged and abs(host - e.first_host) <= MERGE_TOLERANCE_S),
                None,
            )
            if event is None:
                self.events.append(Event(host, {name: (sample, level)}, now))
                continue
            event.first_host = min(event.first_host, host)
            if name not in event.detections or level > event.detections[name][1]:
                event.detections[name] = (sample, level)

    def _drop(self, event: Event) -> None:
        self.events = [e for e in self.events if e is not event]

    def _advance(self, boards: tuple[str, ...], now: float) -> list[Tap]:
        taps = []
        tb = self.timebase
        for event in list(self.events):
            if not event.judged:
                complete = all(
                    self.streams[b].end_host(tb.boards[b]) >= event.first_host + SETTLE_S
                    for b in boards
                    if b in tb.boards
                )
                if not complete and now - event.created < EVENT_WAIT_S:
                    continue
                event.judged, event.judged_at = True, now
                event.usable = boards
                self.counts["events"] += 1
                level = max(level for _, level in event.detections.values())
                if level < self.gate_db:
                    self.counts["below_gate"] += 1
                    self._drop(event)
                    continue
                if event.first_host - self.last_tap_host < REFRACTORY_S:
                    self.counts["refractory"] += 1
                    self._drop(event)
                    continue
                self.last_tap_host = event.first_host  # the refractory period counts from the first edge of this event
            tap = self._finish(event, now)
            if isinstance(tap, str):
                continue
            self._drop(event)
            if tap is None:
                self.counts["incomplete"] += 1
                continue
            self.counts["taps"] += 1
            tap.number = self.counts["taps"]
            taps.append(tap)
        return taps

    def _finish(self, event: Event, now: float):
        """The tap of an event, "wait" while data are missing, or None when fewer than 2 boards are usable."""
        names = [b for b in event.usable if self.alive(b, now) or now - event.judged_at < FINISH_WAIT_S]
        tb = self._timebase(now, tuple(event.usable))
        if tb is None:
            return "wait" if now - event.judged_at < FINISH_WAIT_S else None
        # Centre of the event on the selected clock: the median main rise of the detecting boards.
        rises = []
        for name, (sample, _) in event.detections.items():
            stream = self.streams[name]
            stream.sync_filters()
            frame = sample // HOP
            energy = stream.energy.get(frame, min(frame + MAIN_RISE_FRAMES, stream.energy.end))
            if len(energy) == 0 or sample // HOP + MAIN_RISE_FRAMES > stream.energy.end:
                return "wait" if now - event.judged_at < FINISH_WAIT_S else None
            index = frame + int(np.flatnonzero(energy >= energy.max() - MAIN_RISE_DROP_DB)[0])
            rises.append(float(tb.boards[name].time(index * HOP)))
        centre = float(np.median(rises))
        results, waiting = {}, []
        for name in names:
            stream = self.streams[name]
            board_time = tb.boards[name]
            c = float(board_time.sample(centre))
            result = self._board_tap(stream, board_time, c, event.detections.get(name))
            if result == "wait":
                waiting.append(name)
            elif result is not None:
                results[name] = result
        if waiting and now - event.judged_at < FINISH_WAIT_S:
            return "wait"
        if len(results) < 2:
            return None
        lost = tuple(b for b in self.names if b not in results)
        onset_host = [float(tb.boards[b].host_time(r.onset)) for b, r in results.items()]
        arrivals = []
        for b, r in results.items():
            stream = self.streams[b]
            block = int(r.onset) // BLOCK
            if stream.block_host.start <= block < stream.block_host.end:
                arrivals.append(float(stream.block_host.get(block, block + 1)[0]))
        return Tap(
            boards=results,
            host_time=float(np.mean(onset_host)),
            arrival=min(arrivals) if arrivals else float(np.mean(onset_host)),
            ready=now,
            compute_s=0.0,
            source=tb.source,
            level_db=max(level for _, level in event.detections.values()),
            lost=lost,
        )

    def _board_tap(self, stream: BoardStream, board_time: BoardTime, centre: float, detection) -> BoardTap | str | None:
        """Onset, windows and features of one board for an event at sample `centre`."""
        stream.sync_filters()
        c = round(centre)
        if c + SHARED_PICK_HALF_WINDOW + AUDIO_NEEDED_AFTER_ONSET + 1 > stream.audio.end:
            return "wait"
        causal = stream.pick.view()
        centre_in_ring = centre - stream.pick.start
        if centre_in_ring < PICK_HALF_WINDOW + PICK_NOISE:
            return None
        onset = pick_onset(causal, centre_in_ring, SHARED_PICK_HALF_WINDOW)
        if not np.isfinite(onset):
            onset = pick_onset(causal, centre_in_ring, SHARED_PICK_HALF_WINDOW, SHARED_PICK_NOISE_FACTOR)
        if not np.isfinite(onset):
            onset = pick_onset(causal, centre_in_ring, PICK_HALF_WINDOW, PICK_NOISE_FACTOR)
        if not np.isfinite(onset):
            return None
        onset += stream.pick.start
        whole = int(np.rint(onset))
        first = whole - PRE
        if first < stream.audio.start:
            return None
        if first + AUDIO_LEN > stream.audio.end:
            return "wait"
        window = stream.audio.get(first, first + AUDIO_LEN).copy()
        features = audio_features(window[None, :])[0]
        imu_window = imu_row = None
        if self.use_imu and stream.has_imu:
            index = board_time.imu_index(float(whole))
            if index is not None:
                start = round(index) - IMU_PRE
                if start + IMU_LEN > stream.imu.end:
                    return "wait"
                if start >= stream.imu.start:
                    imu_window = stream.imu.get(start, start + IMU_LEN).copy()
                    imu_row = imu_features(imu_window[None, :, :])[0]
        return BoardTap(
            float(onset),
            float(board_time.time(onset)),
            window,
            features,
            imu_window,
            imu_row,
            float("nan") if detection is None else float(detection[1]),
        )


# --------------------------------------------------------------------------- replay of recorded takes


def board_of(path) -> str:
    """Board name of a take file `<board>_<label>_<stamp>.npz`."""
    return Path(path).name.split("_")[0]


def group_takes(paths) -> list[dict[str, Path]]:
    """Group take files by take, in recording order. A take has one file for each board.

    The key of a take is the part of the file name after the board name. Takes sort by stamp.
    """
    takes: dict[str, dict[str, Path]] = defaultdict(dict)
    for path in (Path(p) for p in paths):
        takes[path.name.split("_", 1)[1]][board_of(path)] = path
    return [takes[key] for key in sorted(takes, key=lambda key: key.removesuffix(".npz").rsplit("_", 1)[-1])]


class _Groups:
    """Rows of an array of block positions, by block."""

    def __init__(self, positions: np.ndarray):
        self.order = np.argsort(positions, kind="stable")
        self.sorted = positions[self.order]

    def rows(self, block: int) -> np.ndarray:
        return self.order[np.searchsorted(self.sorted, block, "left") : np.searchsorted(self.sorted, block, "right")]


def _board_chunks(board: str, z: dict, selected: np.ndarray, replayed_frames: int = 64):
    """The chunks of one board of a take, one for each selected audio block."""
    host, seq = z["audio_host_time"], z["seq"]
    us = z["audio_timestamp"].astype(np.int64)
    block_us = np.concatenate(([0], np.cumsum(wrap_difference(us[1:] - us[:-1], 0)))) + int(us[0])
    imu = None
    if "imu_frame_seq" in z and len(z["imu_frame_seq"]):
        lengths = z["imu_frame_len"].astype(np.int64)
        offsets = np.concatenate(([0], np.cumsum(lengths)))
        frame_us = wrap_difference(z["imu_frame_timestamp"], int(us[0])) + int(us[0])
        imu = _Groups(np.searchsorted(block_us, frame_us, side="left"))
    sync = None
    if "sync_seq" in z and len(z["sync_seq"]):
        position = np.searchsorted(seq, z["sync_seq"])
        found = (position < len(seq)) & (seq[np.minimum(position, len(seq) - 1)] == z["sync_seq"])
        sync = _Groups(np.where(found, position, -1))
    info = str(z["info"]) if "info" in z else ""
    for k in selected:
        chunk = Chunk(
            audio=z["audio"][BLOCK * k : BLOCK * (k + 1)],
            seq=seq[k : k + 1],
            audio_timestamp=z["audio_timestamp"][k : k + 1],
            host_time=host[k : k + 1],
            info=info if k == selected[0] else "",
        )
        if imu is not None:
            frames = imu.rows(int(k))
            if k == selected[0]:  # the frames that came before the part: only the newest ones
                frames = np.concatenate(
                    [imu.order[: np.searchsorted(imu.sorted, k, "left")][-replayed_frames:], frames]
                )
            if len(frames):
                chunk.imu = np.concatenate([z["imu"][offsets[f] : offsets[f + 1]] for f in frames])
                chunk.imu_frame_seq = z["imu_frame_seq"][frames]
                chunk.imu_frame_len = z["imu_frame_len"][frames]
                chunk.imu_frame_timestamp = z["imu_frame_timestamp"][frames]
                chunk.imu_frame_overrun = z["imu_frame_overrun"][frames]
        if sync is not None:
            rows = sync.rows(int(k))
            if len(rows):
                chunk.sync_seq = z["sync_seq"][rows]
                chunk.sync_block = z["sync_block"][rows] if "sync_block" in z else z["sync_seq"][rows]
                chunk.sync_end_ticks = z["sync_end_ticks"][rows]
                chunk.sync_frame = z["sync_frame"][rows]
                chunk.sync_sof_ticks = z["sync_sof_ticks"][rows]
        yield float(host[k]), board, chunk


def take_chunks(files: dict[str, Path], start_s: float = 0.0, seconds: float | None = None):
    """The frames of a recorded take as `(host_time, board, Chunk)` in the order of their arrival.

    One chunk holds one audio block. An IMU frame arrives before the first audio block whose board time
    is not before the frame time, and a sync frame with the audio block of its sequence number.
    `start_s` and `seconds` select a part of the take, counted from the first block that all boards
    have. Returns the iterator, `first_blocks` and `stop_blocks`: the index in the take of the first block
    that each board streams and of the block after the last one. Sample `n` of the stream of a board is
    sample `n + 256 * first_blocks[board]` of the take.
    """
    arrays = {}
    for board, path in files.items():
        with np.load(path) as z:
            arrays[board] = {key: z[key] for key in z.files}
    low = max(float(a["audio_host_time"][0]) for a in arrays.values()) + start_s
    high = np.inf if seconds is None else low + seconds
    selection = {
        board: np.flatnonzero((z["audio_host_time"] >= low) & (z["audio_host_time"] < high))
        for board, z in arrays.items()
    }
    selection = {board: rows for board, rows in selection.items() if len(rows)}
    first_blocks = {board: int(rows[0]) for board, rows in selection.items()}
    stop_blocks = {board: int(rows[-1]) + 1 for board, rows in selection.items()}
    iterators = [_board_chunks(board, arrays[board], rows) for board, rows in selection.items()]
    return heapq.merge(*iterators, key=lambda item: item[0]), first_blocks, stop_blocks
