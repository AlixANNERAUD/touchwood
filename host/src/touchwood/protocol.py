"""Decoder for the frames sent by the `acquisition` firmware (see firmware/acquisition/src/main.rs).

Frame (little-endian): magic A5 5A | type u8 | flags u8 | seq u32 | len u16 | payload.
Audio and IMU payloads start with a u32 timestamp in microseconds of the board clock.
A sync frame follows the audio frame of the same block. It carries the hardware times used by
`touchwood.sync` to align several boards on the USB start-of-frame packets.

The frames have no checksum. The decoder rejects a frame whose length does not match its type,
and discards everything before the first info frame of a session: when a program closes the
port, up to one 64-byte USB packet of the old session stays in the board's USB buffer, and the
next program receives it first. That packet can hold a frame header that announces a payload
longer than the packet itself.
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
TYPE_SYNC = 3
FLAG_OVERRUN = 0x01  # IMU frames: the IMU FIFO overwrote samples before this frame
TIMESTAMP = struct.Struct("<I")
# Sync payload: hardware block index, timer ticks at the end of the block, USB frame number
# (11 bits) of the latest SOF packet, timer ticks at that SOF packet. The timer runs at 16 MHz.
# The hardware block index counts every end of a microphone buffer. It equals the sequence number
# of the frame (the block join key, in the frame header) plus the blocks that an overrun lost.
SYNC = struct.Struct("<IIHI")
SYNC_TIMER_HZ = 16_000_000
IMU_AXES = 6  # accelerometer X, Y, Z, then gyroscope X, Y, Z (raw LSB)
AUDIO_BLOCK = 256  # samples per audio frame
IMU_MAX_SAMPLES = 32  # LSM9DS1 FIFO depth
INFO_MAX = 192
INFO_PREFIX = b"touchwood"


def valid_length(kind: int, length: int) -> bool:
    """True if a payload of `length` bytes is possible for a frame of type `kind`."""
    if kind == TYPE_INFO:
        return len(INFO_PREFIX) <= length <= INFO_MAX
    if kind == TYPE_AUDIO:
        return length == TIMESTAMP.size + 2 * AUDIO_BLOCK
    if kind == TYPE_IMU:
        samples, rest = divmod(length - TIMESTAMP.size, 2 * IMU_AXES)
        return rest == 0 and 1 <= samples <= IMU_MAX_SAMPLES
    if kind == TYPE_SYNC:
        return length == SYNC.size
    return False


@dataclass
class Frame:
    kind: int
    seq: int
    payload: bytes
    flags: int = 0

    def timestamp(self) -> int:
        """Board time in microseconds of the frame.

        Audio: when the block was complete. IMU: when the FIFO level was read, just before the
        samples were read; the newest sample is 0 to ~1 ms older.
        """
        return TIMESTAMP.unpack_from(self.payload)[0]

    def audio(self) -> np.ndarray:
        return np.frombuffer(self.payload, dtype="<i2", offset=TIMESTAMP.size)

    def imu(self) -> np.ndarray:
        """(n, 6) int16 samples."""
        return np.frombuffer(self.payload, dtype="<i2", offset=TIMESTAMP.size).reshape(-1, IMU_AXES)

    def sync(self) -> tuple[int, int, int, int]:
        """(hardware block index, end ticks, USB frame number, SOF ticks) of a sync frame.

        The sequence number of the audio block is `Frame.seq`.
        """
        return SYNC.unpack(self.payload)

    def text(self) -> str:
        return self.payload.decode(errors="replace")


class Decoder:
    """Incremental decoder: feed raw bytes, get complete frames. Resyncs on garbage.

    Create one decoder per opening of the port. With `wait_for_info` (the default), frames
    before the first valid info frame are discarded (see the module docstring).
    """

    def __init__(self, wait_for_info: bool = True) -> None:
        self._buf = bytearray()
        self._synced = not wait_for_info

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
            if not valid_length(kind, length) or (not self._synced and kind != TYPE_INFO):
                del self._buf[:1]  # false magic, or a data frame before the info frame: resync
                continue
            end = HEADER.size + length
            if len(self._buf) < end:
                return frames
            payload = bytes(self._buf[HEADER.size : end])
            # A stale first packet of an old info frame also starts with the prefix. Its announced
            # length then swallows the start of the real info frame, whose magic is not ASCII.
            if kind == TYPE_INFO and not (payload.startswith(INFO_PREFIX) and payload.isascii()):
                del self._buf[:1]
                continue
            self._synced = True
            frames.append(Frame(kind, seq, payload, flags))
            del self._buf[:end]


def encode(kind: int, seq: int, payload: bytes, flags: int = 0) -> bytes:
    """Inverse of the decoder (used for tests / simulation)."""
    return HEADER.pack(MAGIC, kind, flags, seq, len(payload)) + payload
