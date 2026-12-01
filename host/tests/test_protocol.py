"""Tests of the frame decoder, for the sync frame and for the frames that came before it."""

import struct

import numpy as np

from touchwood.protocol import (
    AUDIO_BLOCK,
    SYNC,
    TYPE_AUDIO,
    TYPE_INFO,
    TYPE_SYNC,
    Decoder,
    encode,
    valid_length,
)

INFO = b"touchwood acquisition v1; id=0123456789abcdef; fs=16000; block=256; imu_fs=0"


def audio_payload() -> bytes:
    return struct.pack("<I", 1234) + np.zeros(AUDIO_BLOCK, "<i2").tobytes()


def test_sync_frame_round_trip():
    payload = SYNC.pack(70_000, 0xFFFFFF00, 2047, 12345)
    frames = Decoder().feed(
        encode(TYPE_INFO, 0, INFO) + encode(TYPE_AUDIO, 70_000, audio_payload()) + encode(TYPE_SYNC, 70_000, payload)
    )
    assert [f.kind for f in frames] == [TYPE_INFO, TYPE_AUDIO, TYPE_SYNC]
    assert frames[2].seq == 70_000
    assert frames[2].sync() == (70_000, 0xFFFFFF00, 2047, 12345)


def test_sync_payload_is_14_bytes():
    assert SYNC.size == 14
    assert valid_length(TYPE_SYNC, 14)
    assert not valid_length(TYPE_SYNC, 13)
    assert not valid_length(TYPE_SYNC, 16)


def test_wrong_sync_length_is_resynchronised():
    bad = encode(TYPE_SYNC, 1, b"\x00" * 10)
    good = encode(TYPE_SYNC, 2, SYNC.pack(2, 3, 4, 5))
    frames = Decoder(wait_for_info=False).feed(bad + good)
    assert [f.seq for f in frames] == [2]


def test_byte_by_byte():
    stream = (
        encode(TYPE_INFO, 0, INFO)
        + encode(TYPE_AUDIO, 0, audio_payload())
        + encode(TYPE_SYNC, 0, SYNC.pack(0, 1, 2, 3))
    )
    decoder = Decoder()
    frames = [f for byte in stream for f in decoder.feed(bytes([byte]))]
    assert [f.kind for f in frames] == [TYPE_INFO, TYPE_AUDIO, TYPE_SYNC]
