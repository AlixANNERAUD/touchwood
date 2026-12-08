"""Simulated boards for the tests of the SOF synchronisation.

The simulation has one host clock, in milliseconds. The host sends a SOF packet at each whole
millisecond, with a frame number that counts from `first_frame` and wraps at 2048. Each board has
a timer at 16 MHz with its own rate error and a random start value. It also has an audio clock,
which starts when the board starts. The simulation adds the jitter and the delays of the real
system: the capture of the SOF packet is noisy, the audio callback runs late, the arrival time
on the host has a jitter.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from touchwood.sync import BLOCK, FRAME_WRAP, TICK_WRAP

TICKS_PER_MS = 16_000
TAP_SECONDS = [1.0, 2.3, 3.1, 4.9, 6.0, 7.4, 8.1, 9.7, 10.6, 11.5]  # irregular, as the taps of a person


@dataclass
class SimulatedBoard:
    """The arrays that `record.py` saves for one board, and the truth behind them."""

    seq: np.ndarray
    block: np.ndarray  # hardware block index of each recorded block (truth)
    sync_seq: np.ndarray
    sync_block: np.ndarray
    sync_end_ticks: np.ndarray
    sync_frame: np.ndarray
    sync_sof_ticks: np.ndarray
    audio_host_time: np.ndarray
    start_ms: float  # host time of sample 0 (truth)
    audio_ppm: float

    def index_at(self, host_ms: float) -> float:
        """Sample index (in the recorded array) of a host time (truth)."""
        virtual = (host_ms - self.start_ms) * 16.0 * (1 + self.audio_ppm * 1e-6)
        block = int(virtual // BLOCK)
        position = int(np.flatnonzero(self.block == block)[0])
        return BLOCK * position + virtual - BLOCK * block


def simulate(
    rng: np.random.Generator,
    *,
    start_ms: float,
    timer_ppm: float,
    audio_ppm: float | None = None,
    blocks: int = 1000,
    first_frame: int = 0,
    timer_start: int = 0,
    dropped: tuple[int, ...] = (),
    lost: tuple[int, ...] = (),
    sof_jitter_us: float = 1.0,
    sof_wander_us: float = 0.0,
    outlier_rate: float = 0.0,
    host_offset_s: float = 1000.0,
) -> SimulatedBoard:
    """One board that starts its audio at host time `start_ms`.

    The frame number of the SOF packet sent at host time `n` ms is `first_frame + n`, modulo 2048,
    for every board: the host counter does not depend on the board.

    `audio_ppm` defaults to `timer_ppm`, as on the board where both clocks come from the same
    crystal. `dropped` lists block sequence numbers that never reach the host.

    `sof_wander_us` is the amplitude of a slow drift of the host frame clock: frame `n` starts at
    host time `n + wander(n)`, with one sine period over 8 seconds. It is the same for every board.

    `lost` lists hardware block indices lost to a microphone overrun: when two buffer ends come
    before the driver polls, a single callback delivers block L - 1 (its data is intact) and the
    PDM overwrites block L. The sequence numbers stay contiguous, and block L - 1 has no sync
    frame, because the capture register already holds the time of the newer buffer. For
    consecutive losses, only the block before the first loss loses its sync frame. A loss at
    block 0 removes no sync frame (out of scope: the firmware cannot lose its first block).
    """
    audio_ppm = timer_ppm if audio_ppm is None else audio_ppm
    timer_rate = TICKS_PER_MS * (1 + timer_ppm * 1e-6)
    sample_ms = 1000.0 / 16_000 / (1 + audio_ppm * 1e-6)

    def wander_ms(host_ms):
        return sof_wander_us * 1e-3 * np.sin(2 * np.pi * host_ms / 8000.0)

    def ticks(host_ms):
        return round(timer_start + timer_rate * (host_ms - start_ms)) % TICK_WRAP

    seqs, hardware = [], []
    sync = {"seq": [], "block": [], "end": [], "frame": [], "sof": []}
    arrival = []
    no_sync = {L - 1 for L in lost}
    lost_before = 0
    for hb in range(blocks):
        if hb in lost:
            lost_before += 1
            continue
        s = hb - lost_before
        if s in dropped:
            continue
        seqs.append(s)
        hardware.append(hb)
        end_ms = start_ms + BLOCK * (hb + 1) * sample_ms
        callback_ms = end_ms + rng.uniform(0.02, 0.4)  # the callback runs after the buffer end
        arrival.append(host_offset_s + (callback_ms + 0.3 + rng.normal(0, 0.2)) * 1e-3)
        if hb in no_sync:
            continue
        n = int(np.floor(callback_ms - wander_ms(callback_ms)))  # latest SOF packet
        start_of_frame_ms = n + wander_ms(n)
        if callback_ms - start_of_frame_ms < 0.01:
            continue  # the firmware waits for a SOF packet older than 10 us
        # Fixed delay of the port (0.3 us), the same for all boards.
        sof_ms = start_of_frame_ms + rng.normal(0, sof_jitter_us * 1e-3) + 0.0003
        frame = (first_frame + n) % FRAME_WRAP
        sof_ticks = ticks(sof_ms)
        if outlier_rate and rng.random() < outlier_rate:
            sof_ticks = (sof_ticks + int(rng.choice([-1, 1]) * TICKS_PER_MS)) % TICK_WRAP  # a wrong frame number
        sync["seq"].append(s)
        sync["block"].append(hb)
        sync["end"].append(ticks(end_ms + 0.004))
        sync["frame"].append(frame)
        sync["sof"].append(sof_ticks)
    return SimulatedBoard(
        seq=np.asarray(seqs, dtype=np.uint32),
        block=np.asarray(hardware, dtype=np.uint32),
        sync_seq=np.asarray(sync["seq"], dtype=np.uint32),
        sync_block=np.asarray(sync["block"], dtype=np.uint32),
        sync_end_ticks=np.asarray(sync["end"], dtype=np.uint32),
        sync_frame=np.asarray(sync["frame"], dtype=np.uint16),
        sync_sof_ticks=np.asarray(sync["sof"], dtype=np.uint32),
        audio_host_time=np.asarray(arrival, dtype=np.float64),
        start_ms=start_ms,
        audio_ppm=audio_ppm,
    )


def board_arrays(
    rng: np.random.Generator,
    *,
    start_ms: float,
    timer_ppm: float,
    taps: list[float],
    delay_ms: float,
    sync: bool = True,
    host_time: bool = True,
    blocks: int = 750,
    lost: tuple[int, ...] = (),
) -> dict:
    """The fields of an .npz file of a board that hears taps at host times `taps` (s) after `delay_ms`."""
    board = simulate(rng, start_ms=start_ms, timer_ppm=timer_ppm, blocks=blocks, first_frame=300, lost=lost)
    audio = rng.normal(0, 20, BLOCK * blocks)
    t = np.arange(800) / 16_000
    burst = 8000 * np.exp(-t / 0.004) * np.sin(2 * np.pi * 2000 * t)
    for tap in taps:
        start = round((tap * 1000 + delay_ms - start_ms) * 16 * (1 + timer_ppm * 1e-6))
        if 0 <= start and start + 800 <= len(audio):
            audio[start : start + 800] += burst
    # A block lost to an overrun is missing from the recording: the later samples move up by one block.
    audio = np.delete(audio, np.concatenate([np.arange(BLOCK * h, BLOCK * (h + 1)) for h in lost] or [[]]).astype(int))
    fields = {
        "audio": audio.astype(np.int16),
        "seq": board.seq,
        "audio_host_time": board.audio_host_time,
        "fs": 16_000,
        "info": "touchwood acquisition v1; imu_fs=0",
    }
    if not host_time:
        del fields["audio_host_time"]
    if sync:
        fields.update(
            sync_seq=board.sync_seq,
            sync_block=board.sync_block,
            sync_end_ticks=board.sync_end_ticks,
            sync_frame=board.sync_frame,
            sync_sof_ticks=board.sync_sof_ticks,
        )
    return fields


def write_take(root: Path, session: str, label: str, stamp: str, boards: dict[str, dict]) -> None:
    """Write `<root>/<session>/<board>_<label>_<stamp>.npz`, the layout of `scripts/record.py`."""
    folder = Path(root) / session
    folder.mkdir(parents=True, exist_ok=True)
    for name, fields in boards.items():
        np.savez(folder / f"{name}_{label}_{stamp}.npz", **fields)
