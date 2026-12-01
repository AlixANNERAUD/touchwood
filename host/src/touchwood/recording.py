"""Shared take decoding and crash journal support.

Each journal record is little-endian ``u64 host_time_ns, u32 byte_length,
serial frame bytes``. Records are replayed by ``recover_take.py``.
"""

from __future__ import annotations

import json
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from touchwood.protocol import FLAG_OVERRUN, IMU_AXES, TYPE_AUDIO, TYPE_IMU, TYPE_INFO, TYPE_SYNC

JOURNAL_MAGIC = b"TWJ1"
JOURNAL_HEADER = struct.Struct("<QI")
JOURNAL_META_HEADER = struct.Struct("<4sI")


def lock_is_live(path: Path) -> bool:
    """Return whether the process recorded in a journal lock still exists.

    A process number can be reused: an unrelated live process with the same number keeps the lock
    live. `recover_take.py --force` then overrides it.
    """
    try:
        pid = int(path.read_text().strip())
    except (OSError, ValueError):
        return False
    if pid <= 0:  # 0 and negative values signal process groups: such a lock is damaged, not live
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        return True  # a process of another user has this number
    return True


@dataclass
class Take:
    """Frames received from one board during one take."""

    audio: list = field(default_factory=list)
    seq: list = field(default_factory=list)
    audio_timestamp: list = field(default_factory=list)
    audio_host_time: list = field(default_factory=list)
    imu: list = field(default_factory=list)
    imu_frame_seq: list = field(default_factory=list)
    imu_frame_len: list = field(default_factory=list)
    imu_frame_timestamp: list = field(default_factory=list)
    imu_frame_overrun: list = field(default_factory=list)
    imu_overruns: int = 0
    sync_seq: list = field(default_factory=list)
    sync_block: list = field(default_factory=list)
    sync_end_ticks: list = field(default_factory=list)
    sync_frame: list = field(default_factory=list)
    sync_sof_ticks: list = field(default_factory=list)
    t0: float | None = None

    def finish(self) -> Take:
        """Convert frame lists to arrays."""
        self.audio = np.concatenate(self.audio) if self.audio else np.empty(0, np.int16)
        self.imu = np.concatenate(self.imu) if self.imu else np.empty((0, IMU_AXES), np.int16)
        for name in ("seq", "audio_timestamp", "imu_frame_seq", "imu_frame_len", "imu_frame_timestamp"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.uint32))
        self.imu_frame_overrun = np.asarray(self.imu_frame_overrun, dtype=bool)
        self.audio_host_time = np.asarray(self.audio_host_time, dtype=np.float64)
        for name, dtype in (
            ("sync_seq", np.uint32),
            ("sync_block", np.uint32),
            ("sync_end_ticks", np.uint32),
            ("sync_frame", np.uint16),
            ("sync_sof_ticks", np.uint32),
        ):
            setattr(self, name, np.asarray(getattr(self, name), dtype=dtype))
        return self


def consume_frame(take: Take, frame, host_time: float) -> str | None:
    """Add one decoded frame and return an information string when present."""
    if frame.kind == TYPE_INFO:
        return frame.text()
    if frame.kind == TYPE_AUDIO:
        if take.t0 is None:
            take.t0 = time.time()
        take.audio.append(frame.audio())
        take.seq.append(frame.seq)
        take.audio_timestamp.append(frame.timestamp())
        take.audio_host_time.append(host_time)
    elif frame.kind == TYPE_IMU:
        samples = frame.imu()
        take.imu.append(samples)
        take.imu_frame_seq.append(frame.seq)
        take.imu_frame_len.append(len(samples))
        take.imu_frame_timestamp.append(frame.timestamp())
        take.imu_frame_overrun.append(bool(frame.flags & FLAG_OVERRUN))
        take.imu_overruns += bool(frame.flags & FLAG_OVERRUN)
    elif frame.kind == TYPE_SYNC:
        block, end_ticks, usb_frame, sof_ticks = frame.sync()
        take.sync_seq.append(frame.seq)
        take.sync_block.append(block)
        take.sync_end_ticks.append(end_ticks)
        take.sync_frame.append(usb_frame)
        take.sync_sof_ticks.append(sof_ticks)
    return None


def write_journal_header(file, board: str, info: str, t0: float) -> None:
    """Write journal metadata before its frame records."""
    metadata = json.dumps({"board": board, "info": info, "t0": t0}, separators=(",", ":")).encode()
    file.write(JOURNAL_META_HEADER.pack(JOURNAL_MAGIC, len(metadata)))
    file.write(metadata)


def read_journal_header(path: Path) -> dict:
    """Read journal metadata without consuming its frame records."""
    with path.open("rb") as file:
        header = file.read(JOURNAL_META_HEADER.size)
        if len(header) != JOURNAL_META_HEADER.size:
            raise ValueError(f"truncated journal header: {path}")
        magic, length = JOURNAL_META_HEADER.unpack(header)
        if magic != JOURNAL_MAGIC:
            raise ValueError(f"unsupported journal format: {path}")
        if length > 1_000_000:
            raise ValueError(f"journal metadata is too large: {path}")
        metadata = file.read(length)
        if len(metadata) != length:
            raise ValueError(f"truncated journal metadata: {path}")
    value = json.loads(metadata)
    if not isinstance(value, dict) or not {"board", "info", "t0"} <= value.keys():
        raise ValueError(f"invalid journal metadata: {path}")
    return value


def write_journal_record(file, data: bytes, host_time_ns: int) -> None:
    """Write one host-time and raw serial-read record."""
    file.write(JOURNAL_HEADER.pack(host_time_ns, len(data)))
    file.write(data)


def read_journal(path: Path):
    """Yield ``(host_time_seconds, raw_serial_bytes)`` records from a journal."""
    with path.open("rb") as file:
        header = file.read(JOURNAL_META_HEADER.size)
        if len(header) != JOURNAL_META_HEADER.size:
            raise ValueError(f"truncated journal header: {path}")
        magic, metadata_length = JOURNAL_META_HEADER.unpack(header)
        if magic != JOURNAL_MAGIC:
            raise ValueError(f"unsupported journal format: {path}")
        if metadata_length > 1_000_000:
            raise ValueError(f"journal metadata is too large: {path}")
        if len(file.read(metadata_length)) != metadata_length:
            raise ValueError(f"truncated journal metadata: {path}")
        while True:
            header = file.read(JOURNAL_HEADER.size)
            if not header:
                return
            if len(header) != JOURNAL_HEADER.size:
                return
            host_ns, length = JOURNAL_HEADER.unpack(header)
            data = file.read(length)
            if len(data) != length:
                return
            yield host_ns / 1e9, data
