import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from simulation import board_arrays, write_take

from touchwood.dataset import PRE, load_recordings
from touchwood.features import AUDIO_LEN
from touchwood.protocol import FLAG_OVERRUN, SYNC, TYPE_AUDIO, TYPE_IMU, TYPE_SYNC, Decoder, encode
from touchwood.recording import Take, consume_frame, read_journal, write_journal_header, write_journal_record
from touchwood.taps import detect_onsets, pair_onsets

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import record
from recover_take import lock_is_live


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


def test_guided_quality_check_and_loader_reject_table_ringing(tmp_path):
    generator = np.random.default_rng(42)
    seconds = (0.6, 1.55, 2.45, 3.4, 4.3)
    frames = {}
    takes = {}
    for board, start_ms in (("A", 0), ("B", 28)):
        fields = board_arrays(generator, start_ms=start_ms, timer_ppm=0, taps=list(seconds), delay_ms=0, blocks=320)
        ringing_time = np.arange(800) / 16000
        ringing = (2000 * np.sin(2 * np.pi * 140 * ringing_time) * np.exp(-ringing_time / 0.02)).astype(np.int16)
        for tap in seconds:
            for echo in (0.13, 0.26, 0.39):
                sample = round((tap + echo - start_ms / 1000) * 16000)
                fields["audio"][sample : sample + len(ringing)] += ringing
        assert len(detect_onsets(fields["audio"])) > len(seconds)
        frames[board] = fields
        takes[board] = Take().finish()
        for name, value in fields.items():
            if name not in ("fs", "info"):
                setattr(takes[board], name, value)
    readers = {board: SimpleNamespace(info=fields["info"]) for board, fields in frames.items()}
    quality, warnings = record.check_take(takes, readers, len(seconds), guided_point=True)
    assert quality["taps_A"] == quality["taps_B"] == quality["paired"] == len(seconds)
    assert not any("taps detected" in warning for warning in warnings)
    _, warnings = record.check_take(takes, readers, len(seconds) - 1, guided_point=True)
    assert not any("taps detected" in warning for warning in warnings)
    _, warnings = record.check_take(takes, readers, len(seconds) + 1, guided_point=True)
    assert any("taps detected" in warning for warning in warnings)
    write_take(tmp_path, "guided", "p01_02", "150001", frames)
    raw, labels = load_recordings(tmp_path, drop_invalid_imu=False)
    assert labels == ["p01_02"]
    assert len(raw["y"]) == quality["paired"]


def test_loader_refines_guided_onsets_below_the_frame_step(tmp_path):
    generator = np.random.default_rng(42)
    seconds = [0.6, 1.55, 2.45, 3.4, 4.3]
    delay_ms = 0.7  # The coarse detector has a step of 2 ms.
    frames = {
        board: board_arrays(generator, start_ms=start_ms, timer_ppm=0, taps=seconds, delay_ms=delay, blocks=320)
        for board, start_ms, delay in (("A", 0, 0.0), ("B", 28, delay_ms))
    }
    write_take(tmp_path, "guided", "p01_02", "150001", frames)
    raw, _ = load_recordings(tmp_path, drop_invalid_imu=False)
    assert len(raw["y"]) == len(seconds)
    np.testing.assert_allclose(raw["t_B"] - raw["t_A"], delay_ms, atol=0.1)
    np.testing.assert_allclose(raw["ws_B"] - raw["ws_A"], delay_ms, atol=0.1)


def test_one_missed_pick_keeps_the_coarse_onsets_on_all_boards(tmp_path, capsys):
    generator = np.random.default_rng(42)
    # Board B starts 28 ms later: its first tap is less than 50 ms after the start of its take.
    seconds = [0.0601, 1.0007, 1.9011, 2.8013]  # Off the 2 ms grid.
    frames = {
        board: board_arrays(generator, start_ms=start_ms, timer_ppm=0, taps=seconds, delay_ms=delay, blocks=220)
        for board, start_ms, delay in (("A", 0, 0.0), ("B", 28, 0.7))
    }
    write_take(tmp_path, "guided", "p01_02", "150001", frames)
    raw, _ = load_recordings(tmp_path, drop_invalid_imu=False)
    assert len(raw["y"]) == len(seconds)
    assert "coarse onsets kept for 1 of 4 matched taps" in capsys.readouterr().out
    for board in ("A", "B"):
        audio = frames[board]["audio"]
        starts = [
            next(i for i in range(len(audio) - AUDIO_LEN + 1) if np.array_equal(audio[i : i + AUDIO_LEN], window))
            for window in raw[f"audio_{board}"]
        ]
        # A coarse onset is the start of a 32-sample frame.
        on_grid = (np.array(starts) + PRE) % 32 == 0
        assert on_grid[0]
        assert not on_grid[1:].all()


def test_journal_replay_preserves_take_fields(tmp_path):
    samples = np.arange(256, dtype="<i2")
    raw = encode(TYPE_AUDIO, 4, struct.pack("<I", 123) + samples.tobytes())
    raw += encode(TYPE_SYNC, 4, SYNC.pack(4, 1000, 3, 2000))
    path = tmp_path / "A_tap_010203.partial"
    with path.open("wb") as file:
        write_journal_header(file, "A", "info=test", 12.5)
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


def test_imu_fifo_overrun_is_saved_in_take(tmp_path):
    samples = np.arange(6, dtype="<i2").reshape(1, 6)
    frame = encode(TYPE_IMU, 12, struct.pack("<I", 456) + samples.tobytes(), FLAG_OVERRUN)
    take = Take()
    for decoded in Decoder(wait_for_info=False).feed(frame):
        consume_frame(take, decoded, 2.0)
    take.finish()
    assert take.imu_frame_overrun.tolist() == [True]


def test_journal_metadata_preserves_info_and_start_time(tmp_path):
    path = tmp_path / "A_tap_010203.partial"
    with path.open("wb") as file:
        write_journal_header(file, "A", "id=chip; imu_fs=119", 12.5)
    from touchwood.recording import read_journal_header

    assert read_journal_header(path) == {"board": "A", "info": "id=chip; imu_fs=119", "t0": 12.5}


def test_save_take_is_atomic_and_refuses_duplicate_output(tmp_path):
    take = Take()
    take.finish()
    arguments = SimpleNamespace(condition="", operator="", notes="")
    readers = {"A": SimpleNamespace(info="")}
    record.save_take(tmp_path, "tap", {"A": take}, readers, {}, arguments, stamp="010203")
    assert (tmp_path / "A_tap_010203.npz").exists()
    with np.load(tmp_path / "A_tap_010203.npz") as saved:
        assert "imu_frame_overrun" in saved
    assert not list(tmp_path.glob("*.tmp"))
    try:
        record.save_take(tmp_path, "tap", {"A": take}, readers, {}, arguments, stamp="010203")
    except FileExistsError:
        pass
    else:
        raise AssertionError("duplicate output was overwritten")


def test_save_take_handles_an_existing_different_csv_header(tmp_path):
    (tmp_path / "takes.csv").write_text("stamp,label,notes\nold,old,recovered\n")
    take = Take()
    take.finish()
    arguments = SimpleNamespace(condition="", operator="", notes="")
    record.save_take(
        tmp_path,
        "tap",
        {"A": take},
        {"A": SimpleNamespace(info="")},
        {},
        arguments,
        stamp="010204",
    )
    assert "010204,tap," in (tmp_path / "takes.csv").read_text()


def test_reader_reports_unplug_errors_and_refuses_restart(monkeypatch, tmp_path):
    class BrokenSerial:
        @property
        def in_waiting(self):
            raise OSError("device removed")

        def read(self, _count):
            return b""

        def close(self):
            pass

    monkeypatch.setattr(record.serial, "Serial", lambda *args, **kwargs: BrokenSerial())
    reader = record.BoardReader("A", "fake")
    reader.run()
    assert isinstance(reader.error, OSError)
    assert not reader.alive
    try:
        reader.start_take_with_journal(tmp_path / "A_tap_010203.partial")
    except RuntimeError:
        pass
    else:
        raise AssertionError("dead reader accepted a new take")


def test_reader_refuses_a_live_journal_lock(monkeypatch, tmp_path):
    class IdleSerial:
        def close(self):
            pass

    monkeypatch.setattr(record.serial, "Serial", lambda *args, **kwargs: IdleSerial())
    reader = record.BoardReader("A", "fake")
    path = tmp_path / "A_tap_010203.partial"
    lock = path.with_name(path.name + ".lock")
    lock.write_text(f"{os.getpid()}\n")
    try:
        reader.start_take_with_journal(path)
    except RuntimeError:
        pass
    else:
        raise AssertionError("live journal lock was ignored")


def test_stale_lock_is_recoverable_and_close_releases_lock(monkeypatch, tmp_path):
    class IdleSerial:
        def close(self):
            pass

    monkeypatch.setattr(record.serial, "Serial", lambda *args, **kwargs: IdleSerial())
    path = tmp_path / "A_tap_010203.partial"
    lock = path.with_name(path.name + ".lock")
    lock.write_text("999999999\n")
    assert not lock_is_live(lock)
    reader = record.BoardReader("A", "fake")
    reader.start_take_with_journal(path)
    reader.close()
    assert not lock.exists()


def test_stop_take_keeps_data_when_journal_fsync_fails(monkeypatch, tmp_path):
    class IdleSerial:
        def close(self):
            pass

    monkeypatch.setattr(record.serial, "Serial", lambda *args, **kwargs: IdleSerial())
    reader = record.BoardReader("A", "fake")
    path = tmp_path / "A_tap_010203.partial"
    reader.start_take_with_journal(path)

    def fail_fsync(_descriptor):
        raise OSError("disk full")

    monkeypatch.setattr(record.os, "fsync", fail_fsync)
    take = reader.stop_take()
    assert take.audio.size == 0
    assert isinstance(reader.error, OSError)
    assert reader.journal is None
    reader.close()


def test_short_journal_header_is_reported_as_damaged(tmp_path):
    from touchwood.recording import read_journal_header

    path = tmp_path / "broken.partial"
    path.write_bytes(b"\x00")
    try:
        read_journal_header(path)
    except ValueError as exc:
        assert "truncated" in str(exc)
    else:
        raise AssertionError("short journal header was accepted")


def test_close_keeps_a_lock_that_another_process_holds(monkeypatch, tmp_path):
    class IdleSerial:
        def close(self):
            pass

    monkeypatch.setattr(record.serial, "Serial", lambda *args, **kwargs: IdleSerial())
    reader = record.BoardReader("A", "fake")
    path = tmp_path / "A_tap_010203.partial"
    lock = path.with_name(path.name + ".lock")
    lock.write_text(f"{os.getpid()}\n")  # live: the lock of another record.py
    try:
        reader.start_take_with_journal(path)
    except RuntimeError as error:
        assert "already locked" in str(error)
    else:
        raise AssertionError("live journal lock was ignored")
    reader.alive = False
    reader.close()
    assert lock.exists()


def test_damaged_takes_csv_stops_before_any_npz_is_written(tmp_path):
    (tmp_path / "takes.csv").write_text("stamp,label\n010101,tap,extra\n")
    take = Take()
    take.finish()
    arguments = SimpleNamespace(condition="", operator="", notes="")
    readers = {"A": SimpleNamespace(info="")}
    try:
        record.save_take(tmp_path, "tap", {"A": take}, readers, {}, arguments, stamp="010203")
    except ValueError as error:
        assert "more fields than the header" in str(error)
    else:
        raise AssertionError("a damaged takes.csv was accepted")
    assert not list(tmp_path.glob("*.npz")) and not list(tmp_path.glob(".*.tmp"))


def test_a_failed_npz_write_leaves_no_temporary_file(monkeypatch, tmp_path):
    take = Take()
    take.finish()
    arguments = SimpleNamespace(condition="", operator="", notes="")
    readers = {"A": SimpleNamespace(info="")}

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(record.np, "savez_compressed", fail)
    try:
        record.save_take(tmp_path, "tap", {"A": take}, readers, {}, arguments, stamp="010203")
    except OSError as error:
        assert "disk full" in str(error)
    else:
        raise AssertionError("the injected write error was not raised")
    assert not list(tmp_path.glob(".*.tmp")) and not list(tmp_path.glob("*.npz"))


def test_lock_with_a_damaged_process_number_is_stale(tmp_path):
    lock = tmp_path / "A.partial.lock"
    for content in ("0", "-1", "99999999999999999999"):
        lock.write_text(content)
        assert not lock_is_live(lock)


def double_tap_takes(seconds):
    generator = np.random.default_rng(7)
    frames, takes = {}, {}
    for board, start_ms in (("A", 0), ("B", 28)):
        fields = board_arrays(generator, start_ms=start_ms, timer_ppm=0, taps=list(seconds), delay_ms=0, blocks=320)
        frames[board] = fields
        takes[board] = Take().finish()
        for name, value in fields.items():
            if name not in ("fs", "info"):
                setattr(takes[board], name, value)
    readers = {board: SimpleNamespace(info=fields["info"]) for board, fields in frames.items()}
    return takes, readers


@pytest.mark.parametrize("guided_point", [True, False])
def test_a_double_tap_take_warns_unless_it_has_exactly_two_taps(guided_point):
    # Target 2 is one double tap: unlike other targets, one tap more or less is not accepted,
    # because such a take forms no pair. `guided_point=False` is the detector of `--zones` takes.
    for seconds, warns in (((0.6, 1.0), False), ((0.6,), True), ((0.6, 1.0, 2.2), True)):
        takes, readers = double_tap_takes(seconds)
        quality, warnings = record.check_take(takes, readers, 2, guided_point=guided_point)
        assert quality["taps_A"] == quality["taps_B"] == len(seconds)
        assert any("taps detected" in warning for warning in warnings) == warns, seconds
    takes, readers = double_tap_takes((0.6, 1.0, 2.2))
    _, warnings = record.check_take(takes, readers, 3, guided_point=guided_point)
    assert not any("taps detected" in warning for warning in warnings)
