"""Decoder for the frames sent by the `acquisition` firmware (see firmware/acquisition/src/main.rs).

Frame (little-endian): magic A5 5A | type u8 | flags u8 | seq u32 | len u16 | payload.
Audio and IMU payloads start with a u32 timestamp in microseconds of the board clock.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"\xa5\x5a"
HEADER = struct.Struct("<2sBBIH")
TYPE_INFO = 0
TYPE_AUDIO = 1
TYPE_IMU = 2
FLAG_OVERRUN = 0x01  # IMU frames: the IMU FIFO overwrote samples before this frame
TIMESTAMP = struct.Struct("<I")
IMU_AXES = 6  # accelerometer X, Y, Z, then gyroscope X, Y, Z (raw LSB)


@dataclass
class Frame:
    kind: int
    seq: int
    payload: bytes
    flags: int = 0

    def timestamp(self) -> int:
        """Board time in microseconds at which the last sample of the frame was read."""
        return TIMESTAMP.unpack_from(self.payload)[0]

    def audio(self) -> np.ndarray:
        return np.frombuffer(self.payload, dtype="<i2", offset=TIMESTAMP.size)

    def imu(self) -> np.ndarray:
        """(n, 6) int16 samples."""
        return np.frombuffer(self.payload, dtype="<i2", offset=TIMESTAMP.size).reshape(-1, IMU_AXES)

    def text(self) -> str:
        return self.payload.decode(errors="replace")


class Decoder:
    """Incremental decoder: feed raw bytes, get complete frames. Resyncs on garbage."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[Frame]:
        self._buf += data
        frames = []
        while True:
            start = self._buf.find(MAGIC)
            if start < 0:
                del self._buf[:-1]  # keep a possible first magic byte
                return frames
            del self._buf[:start]
            if len(self._buf) < HEADER.size:
                return frames
            _, kind, flags, seq, length = HEADER.unpack_from(self._buf)
            if kind not in (TYPE_INFO, TYPE_AUDIO, TYPE_IMU) or length > 4096:
                del self._buf[:1]  # false magic, resync
                continue
            end = HEADER.size + length
            if len(self._buf) < end:
                return frames
            frames.append(Frame(kind, seq, bytes(self._buf[HEADER.size : end]), flags))
            del self._buf[:end]


def encode(kind: int, seq: int, payload: bytes, flags: int = 0) -> bytes:
    """Inverse of the decoder (used for tests / simulation)."""
    return HEADER.pack(MAGIC, kind, flags, seq, len(payload)) + payload
