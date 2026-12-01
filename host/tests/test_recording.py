import struct

import numpy as np

from touchwood.protocol import SYNC, TYPE_AUDIO, TYPE_SYNC, Decoder, encode
from touchwood.recording import Take, consume_frame, read_journal, write_journal_record
from touchwood.taps import pair_onsets


def old_pair_onsets(a, b, tol=480):
    best, best_offset = -1, 0
    for offset in np.unique((b[None, :] - a[:, None]).ravel()):
        hits = np.sum(np.min(np.abs(b[None, :] - (a[:, None] + offset)), axis=1) <= tol)
        if hits > best:
            best, best_offset = hits, offset
    pairs = []
    for onset in a:
        index = np.argmin(np.abs(b - (onset + best_offset)))
        if abs(b[index] - (onset + best_offset)) <= tol:
            pairs.append((onset, b[index]))
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def test_pair_onsets_matches_reference_on_random_inputs():
    rng = np.random.default_rng(42)
    for count in (5, 20, 40):
        for _ in range(10):
            a = np.sort(rng.integers(0, 100_000, count))
            b = np.sort(rng.integers(0, 100_000, count))
            np.testing.assert_array_equal(pair_onsets(a, b), old_pair_onsets(a, b))


def test_journal_replay_preserves_take_fields(tmp_path):
    samples = np.arange(256, dtype="<i2")
    raw = encode(TYPE_AUDIO, 4, struct.pack("<I", 123) + samples.tobytes())
    raw += encode(TYPE_SYNC, 4, SYNC.pack(4, 1000, 3, 2000))
    path = tmp_path / "A_tap_010203.partial"
    with path.open("wb") as file:
        write_journal_record(file, raw, 1_000_000_000)

    take = Take()
    decoder = Decoder(wait_for_info=False)
    for host_time, data in read_journal(path):
        for frame in decoder.feed(data):
            consume_frame(take, frame, host_time)
    take.finish()

    np.testing.assert_array_equal(take.audio, samples)
    np.testing.assert_array_equal(take.seq, [4])
    np.testing.assert_array_equal(take.sync_seq, [4])
    np.testing.assert_array_equal(take.sync_block, [4])
    np.testing.assert_array_equal(take.sync_end_ticks, [1000])
    np.testing.assert_array_equal(take.sync_frame, [3])
    np.testing.assert_array_equal(take.sync_sof_ticks, [2000])
    np.testing.assert_array_equal(take.audio_host_time, [1.0])
