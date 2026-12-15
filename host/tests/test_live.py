"""The live demonstration: the stream engine, the adapting classifier, and a replay of session 2.

The tests with simulated boards run everywhere. The tests with recorded takes need session 2
(`20261208_table1_s2`). They read it from `$TOUCHWOOD_RAW_DATA` or `host/data/raw`, and skip when it is
absent. The session is never written: the tests link the files of one take into a temporary folder.
"""

import csv
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from simulation import write_take
from sweep_data import make_dataset
from test_session_two_pipeline import simulate_take

from touchwood import live
from touchwood import sweep as S
from touchwood.dataset import load_recordings
from touchwood.features import audio_features, imu_features

HOST = Path(__file__).resolve().parents[1]
SESSION = "20261208_table1_s2"
RAW = Path(os.environ.get("TOUCHWOOD_RAW_DATA", HOST / "data" / "raw"))
needs_session = pytest.mark.skipif(not (RAW / SESSION).is_dir(), reason="session 2 is not in the data directory")


@pytest.fixture(scope="module")
def demo():
    path = HOST / "scripts" / "live_demo.py"
    specification = importlib.util.spec_from_file_location("live_demo", path)
    module = importlib.util.module_from_spec(specification)
    sys.modules["live_demo"] = module
    specification.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- the ring and the stream


def test_a_ring_keeps_the_newest_samples_by_absolute_number():
    ring = live.Ring(100, np.int16, align=8)
    for first in range(0, 1000, 40):
        ring.append(np.arange(first, first + 40, dtype=np.int16))
    assert ring.end == 1000 and ring.start % 8 == 0 and 100 <= ring.n <= 200
    np.testing.assert_array_equal(ring.get(ring.start, ring.end), np.arange(ring.start, 1000))
    np.testing.assert_array_equal(ring.get(990, 1000), np.arange(990, 1000))
    ring.clear(5000)
    assert (ring.start, ring.end) == (5000, 5000)


def test_a_difference_of_32_bit_counters_wraps():
    values = np.array([5, 2**32 - 3, 2**31 + 7])
    np.testing.assert_array_equal(live.wrap_difference(values, 2**32 - 10), [15, 7, -(2**31) + 17])


POSITIONS = {"A": (30, 70), "B": (140, 60), "C": (50, 10), "D": (110, 10)}


def simulated_take(tmp_path, seconds, centres, boards=("A", "B", "C"), imu=True, seed=3):
    """A take of simulated boards that hear taps at `seconds` (host time), at the `centres` in cm."""
    delays = {b: np.linalg.norm(np.asarray(centres) - POSITIONS[b], axis=1) * 10 / 440 for b in boards}  # ms, 440 m/s
    fields = simulate_take(np.random.default_rng(seed), np.asarray(seconds), delays, imu_offset_ms=50)
    if not imu:
        for b in fields:
            for key in [k for k in fields[b] if k.startswith("imu")]:
                del fields[b][key]
            fields[b]["info"] = "touchwood acquisition v1; imu_fs=0"
    write_take(tmp_path, "s", "take", "120000", fields)
    files = {b: tmp_path / "s" / f"{b}_take_120000.npz" for b in boards}
    return files, delays


def run_engine(engine, chunks, drop=None):
    """Feed the chunks of a take. `drop(board, host)` is true for a chunk that the board never sends."""
    taps = []
    for host, board, chunk in chunks:
        if drop is not None and drop(board, host):
            continue
        taps += engine.ingest({board: chunk}, host)
    return taps


TAP_SECONDS = [3.0, 3.35, 5.2, 6.5, 6.9, 8.1, 9.4, 11.0]
TAP_CENTRES = [(20, 20), (20, 20), (100, 60), (60, 20), (60, 20), (140, 20), (30, 60), (110, 50)]


def test_the_engine_finds_simulated_taps_and_their_time_differences(tmp_path):
    files, delays = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    chunks, _, _ = live.take_chunks(files)
    engine = live.LiveEngine(("A", "B", "C"))
    taps = run_engine(engine, chunks)
    assert len(taps) == len(TAP_SECONDS)
    assert {tap.source for tap in taps} == {"sync_frames"}
    for tap, i in zip(taps, range(len(taps))):
        assert sorted(tap.boards) == ["A", "B", "C"] and tap.lost == ()
        for b in "BC":
            measured = tap.boards[b].time_ms - tap.boards["A"].time_ms
            assert measured == pytest.approx(delays[b][i] - delays["A"][i], abs=0.12)
        assert all(tap.boards[b].imu is not None and tap.boards[b].audio.shape == (26,) for b in tap.boards)
        assert tap.boards["A"].audio_window.shape == (live.AUDIO_LEN,)
        assert tap.boards["A"].imu_window.shape == (live.IMU_LEN, 6)
    # The windows are the ones of the offline cut: the onset sample is `PRE` samples into the window.
    for tap in taps:
        window = tap.boards["A"].audio_window.astype(float)
        assert np.argmax(np.abs(window - window.mean())) < live.PRE + 80
    assert engine.counts["taps"] == len(TAP_SECONDS)


def test_the_wait_of_a_tap_is_the_imu_window_and_the_engine_time_is_short(tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    chunks, _, _ = live.take_chunks(files)
    taps = run_engine(live.LiveEngine(("A", "B", "C")), chunks)
    for tap in taps:
        # 100 IMU samples at 1 kHz, the frames of 20 samples, 16 ms blocks.
        assert 0.09 < tap.wait_s < 0.20
        assert tap.compute_s < 0.1
        assert tap.arrival <= tap.ready


def test_a_weak_event_is_not_a_tap(tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS[:3], TAP_CENTRES[:3])
    chunks, _, _ = live.take_chunks(files)
    engine = live.LiveEngine(("A", "B", "C"), gate_db=200.0)
    assert run_engine(engine, chunks) == []
    assert engine.counts["below_gate"] >= 3


def test_a_board_that_stops_does_not_stop_the_engine(tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    chunks, _, _ = live.take_chunks(files)
    engine = live.LiveEngine(("A", "B", "C"))
    origin = None

    def board_c_stops(board, host):
        nonlocal origin
        origin = host if origin is None else origin
        return board == "C" and host - origin > 7.5

    taps = run_engine(engine, chunks, board_c_stops)
    assert len(taps) == len(TAP_SECONDS)
    complete = [tap for tap in taps if tap.lost == ()]
    reduced = [tap for tap in taps if tap.lost == ("C",)]
    assert len(complete) == 5 and len(reduced) == 3
    for tap in reduced:
        assert sorted(tap.boards) == ["A", "B"]
    status = engine.status(origin + 12.0)
    assert status["C"] == "lost" and status["A"] == "ok"


def test_the_engine_needs_two_boards(tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    chunks, _, _ = live.take_chunks(files)
    taps = run_engine(live.LiveEngine(("A", "B", "C")), chunks, lambda board, host: board == "A")
    assert [tap for tap in taps if len(tap.boards) < 2] == []
    # B and C still hear the taps: the engine works with the two that remain.
    assert len(taps) == len(TAP_SECONDS)


def test_lost_blocks_empty_the_buffers_and_the_engine_recovers(tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    chunks, _, _ = live.take_chunks(files)
    engine = live.LiveEngine(("A", "B", "C"))
    seen = {"B": 0}

    def board_b_loses_blocks(board, host):
        if board != "B":
            return False
        seen["B"] += 1
        return 200 <= seen["B"] < 203  # three blocks, 3.2 s into the take

    taps = run_engine(engine, chunks, board_b_loses_blocks)
    assert any("gap in the block numbers" in note for note in engine.notes)
    assert any(r.startswith("gap in the block numbers") for r in engine.streams["B"].resets)
    # The tap at 3.35 s comes after the gap: board B has no history, so the model of A and C takes it.
    assert taps[0].lost == () and taps[1].lost == ("B",)
    # Board B needs 2 s of audio again. The taps from 6.5 s on have the three boards.
    assert all(sorted(tap.boards) == ["A", "B", "C"] for tap in taps[3:]) and len(taps) == len(TAP_SECONDS)


def test_a_board_without_an_imu_gives_taps_without_imu_features(tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS[:4], TAP_CENTRES[:4], imu=False)
    chunks, _, _ = live.take_chunks(files)
    taps = run_engine(live.LiveEngine(("A", "B", "C")), chunks)
    assert len(taps) == 4
    assert all(p.imu is None and p.audio is not None for tap in taps for p in tap.boards.values())


def test_a_take_without_sync_frames_uses_the_host_arrival_time(tmp_path):
    delays = {b: np.zeros(3) for b in "ABC"}
    fields = simulate_take(np.random.default_rng(1), np.array([3.0, 5.0, 6.5]), delays, imu_offset_ms=50, sync=False)
    write_take(tmp_path, "s", "take", "120000", fields)
    files = {b: tmp_path / "s" / f"{b}_take_120000.npz" for b in "ABC"}
    chunks, _, _ = live.take_chunks(files)
    engine = live.LiveEngine(("A", "B", "C"))
    # Without sync frames, no board is warm: the engine reports it and finds no tap.
    assert run_engine(engine, chunks) == []
    assert engine.status(1e9)["A"] in {"lost", "warming up"}


def test_taps_of_one_take_are_grouped_by_stamp(tmp_path):
    for stamp in ("120000", "110000"):
        for board in "AB":
            (tmp_path / f"{board}_label_{stamp}.npz").touch()
    takes = live.group_takes(sorted(tmp_path.glob("*.npz")))
    assert [sorted(t) for t in takes] == [["A", "B"], ["A", "B"]]
    assert takes[0]["A"].name.endswith("110000.npz")


# --------------------------------------------------------------------------- features and classifier


def test_the_live_feature_vector_has_the_columns_of_the_sweep_matrix(demo):
    dataset = make_dataset(boards=("A", "B", "C"))
    for subset in (("A", "B", "C"), ("B", "C"), ("A", "C")):
        data = dataset.for_configuration(S.Configuration(subset, "both", True, (4, 2), "rf"))
        vectors = demo.feature_vector(subset, dataset.audio, dataset.imu, dataset.times)
        np.testing.assert_allclose(vectors[data.rows], data.matrix[data.rows], equal_nan=True)


def test_subsets_have_at_least_two_boards_and_the_largest_comes_first(demo):
    assert demo.subsets_of(("A", "B", "C")) == [("A", "B", "C"), ("A", "B"), ("A", "C"), ("B", "C")]
    assert demo.subsets_of(("A", "B", "C"), 3) == [("A", "B", "C")]
    assert len(demo.subsets_of(tuple("ABCD"))) == 11


def small_model(demo, boards=("A", "B", "C"), n_per_zone=30, seed=0, minimum=2):
    """A model of random features that depend a little on the zone. It is not a result."""
    transfer = demo.load_script("session_transfer")
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(8), n_per_zone)
    source = {
        "audio": {b: rng.normal(size=(len(y), 26)) + y[:, None] * 0.7 for b in boards},
        "imu": {b: rng.normal(size=(len(y), 42)) - y[:, None] * 0.4 for b in boards},
        "times": {b: rng.normal(size=len(y)) * 0.3 + (i * y) * 0.2 for i, b in enumerate(boards)},
        "y": y,
    }
    parameters = {"max_features": "sqrt", "min_samples_leaf": 1}
    estimators = {}
    for subset in demo.subsets_of(boards, minimum):
        matrix = demo.source_matrix(source, subset)
        estimators["".join(subset)] = transfer.fit_sklearn(matrix, y, "rf", parameters, np.arange(len(y)), 0)
    return {
        "format": demo.MODEL_FORMAT,
        "boards": boards,
        "parameters": parameters,
        "seed": 0,
        "minimum_boards": minimum,
        "source": source,
        "estimators": estimators,
    }


def fake_tap(number, host, zone, boards=("A", "B", "C"), seed=0, imu=True):
    rng = np.random.default_rng(seed + number)
    parts = {}
    for i, b in enumerate(boards):
        parts[b] = live.BoardTap(
            onset=0.0,
            time_ms=float(rng.normal() * 0.3 + i * zone * 0.2),
            audio_window=np.zeros(live.AUDIO_LEN, np.int16),
            audio=rng.normal(size=26) + zone * 0.7,
            imu_window=None,
            imu=(rng.normal(size=42) - zone * 0.4) if imu else None,
            level_db=50.0,
        )
    return live.Tap(parts, host, host, host + 0.1, 0.0, "sync_frames", 50.0, (), number)


def test_the_first_taps_give_the_statistics_and_are_not_classified(demo):
    classifier = demo.Classifier(small_model(demo), warmup=4)
    results = [classifier.process(fake_tap(i, i * 2.0, i % 8)) for i in range(6)]
    assert [r.state for r in results] == ["warm-up"] * 4 + ["ok"] * 2
    assert [r.statistics for r in results[:5]] == [0, 1, 2, 3, 4]
    assert classifier.taps_in_statistics == 6
    assert results[4].boards == "ABC" and results[4].probabilities.sum() == pytest.approx(1.0)


def test_each_tap_is_classified_with_the_statistics_of_the_taps_before_it(demo):
    transfer = demo.load_script("session_transfer")
    classifier = demo.Classifier(small_model(demo), warmup=3)
    taps = [fake_tap(i, i * 2.0, (i * 3) % 8) for i in range(8)]
    vectors = [demo.feature_vector(("A", "B", "C"), *demo.tap_arrays(t, ("A", "B", "C")))[0] for t in taps]
    for i, tap in enumerate(taps):
        result = classifier.process(tap)
        if i >= 3:
            history = np.array(vectors[:i])
            scale = history.std(axis=0)
            scale[scale <= 1e-12] = 1.0
            expected = classifier._probabilities("ABC", (vectors[i] - history.mean(axis=0)) / scale)
            np.testing.assert_allclose(result.probabilities, expected, atol=1e-9)
    # The running statistics equal the statistics of all the taps (population standard deviation).
    mean, scale = classifier.statistics["ABC"].mean_scale()
    np.testing.assert_allclose(mean[0], np.array(vectors).mean(axis=0))
    np.testing.assert_allclose(scale[0], np.array(vectors).std(axis=0))
    del transfer


def test_two_taps_less_than_0_6_s_apart_are_a_double_tap_with_the_mean_probability(demo):
    classifier = demo.Classifier(small_model(demo), warmup=2)
    for i in range(2):
        classifier.pair(classifier.process(fake_tap(i, 10.0 + i * 3, 0)))
    first = classifier.process(fake_tap(10, 20.0, 5))
    assert classifier.pair(first) is None
    second = classifier.process(fake_tap(11, 20.4, 5))
    double = classifier.pair(second)
    assert double is not None and (double.first, double.second) == (10, 11)
    assert double.interval_s == pytest.approx(0.4)
    np.testing.assert_allclose(double.probabilities, (first.probabilities + second.probabilities) / 2)
    assert double.zone == int(np.argmax(double.probabilities)) and double.confidence == double.probabilities.max()
    # A tap that is already in a pair does not pair again.
    assert classifier.pair(classifier.process(fake_tap(12, 20.7, 5))) is None
    # Two taps 0.7 s apart are two single taps.
    assert classifier.pair(classifier.process(fake_tap(13, 21.4, 2))) is None


def test_a_board_that_does_not_hear_the_tap_leaves_the_model_of_the_other_boards(demo):
    classifier = demo.Classifier(small_model(demo), warmup=3)
    for i in range(5):
        classifier.process(fake_tap(i, i * 2.0, i % 8))
    two = classifier.process(fake_tap(5, 12.0, 3, boards=("B", "C")))
    assert two.state == "ok" and two.boards == "BC"
    without_imu = classifier.process(fake_tap(6, 14.0, 3, boards=("A", "B", "C"), imu=False))
    assert without_imu.state == "ignored" and "needs at least 2" in without_imu.message
    one = classifier.process(fake_tap(7, 16.0, 3, boards=("A",)))
    assert one.state == "ignored"
    # The statistics of AB did not see the tap that board A missed.
    assert classifier.counts["AB"] == 5 and classifier.counts["BC"] == 6


def test_the_calibration_asks_each_zone_the_same_number_of_times_in_random_order(demo):
    import random

    calibration = demo.Calibration(4, random.Random(1))
    assert sorted(calibration.targets) == sorted(list(range(8)) * 4)
    assert calibration.targets != sorted(calibration.targets)
    assert calibration.target == calibration.targets[0] and not calibration.done
    calibration.add({"ABC": np.zeros(3)})
    calibration.undo()
    assert len(calibration.entries) == 0


def test_the_calibration_gives_the_first_statistics_and_may_fit_again_with_weight_10(demo, monkeypatch):
    model = small_model(demo)
    classifier = demo.Classifier(model, warmup=8)
    rng = np.random.default_rng(5)
    taps = [fake_tap(i, i * 2.0, zone, seed=100) for i, zone in enumerate(rng.permutation(np.repeat(np.arange(8), 2)))]
    entries = [(int(zone), classifier.vectors(tap)) for zone, tap in zip(range(16), taps)]
    before = dict(classifier.estimators)
    classifier.calibrate(entries, refit=False, log=lambda text: None)
    assert classifier.estimators == before
    matrix = np.array([e[1]["ABC"] for e in entries])
    mean, scale = classifier.statistics["ABC"].mean_scale()
    np.testing.assert_allclose(mean[0], matrix.mean(axis=0))
    np.testing.assert_allclose(scale[0], matrix.std(axis=0))
    assert classifier.taps_in_statistics == 16
    # With the refit, every model is fitted again, and each calibration tap has weight 10.
    seen = []
    original = classifier.transfer.fit_sklearn

    def spy(matrix, y, model_name, parameters, train, seed, weights=None):
        seen.append((len(y), weights))
        return original(matrix, y, model_name, parameters, train, seed, weights)

    monkeypatch.setattr(classifier.transfer, "fit_sklearn", spy)
    classifier.calibrate(entries, refit=True, log=lambda text: None)
    assert len(seen) == 4  # ABC, AB, AC, BC
    for size, weights in seen:
        assert size == len(model["source"]["y"]) + 16
        assert weights[:-16].tolist() == [1.0] * (size - 16) and weights[-16:].tolist() == [10.0] * 16
    assert all(classifier.estimators[k] is not before[k] for k in before)


def test_the_session_prompts_the_calibration_then_classifies(demo):
    import random

    model = small_model(demo)
    classifier = demo.Classifier(model, warmup=4)
    lines = []
    session = demo.Session(classifier, demo.Calibration(1, random.Random(2)), refit=False, log=lines.append)
    assert session.calibrating and "Calibration 1 / 8" in session.prompt()
    heard_by_two = fake_tap(0, 1.0, 0, boards=("B", "C"))
    result, double = session.on_tap(heard_by_two)
    assert result.state == "ignored" and double is None and len(session.calibration.entries) == 0
    for i in range(8):
        session.on_tap(fake_tap(i + 1, 2.0 + i * 2, session.calibration.target))
    assert not session.calibrating and classifier.taps_in_statistics == 8
    result, _ = session.on_tap(fake_tap(20, 30.0, 4))
    assert result.state == "ok" and result.zone is not None
    assert any("calibration done" in line for line in lines) and any("single zone" in line for line in lines)


def test_zone_centres_and_names(demo):
    assert demo.zone_centre_cm(0) == (20.0, 20.0)
    assert demo.zone_centre_cm(7) == (140.0, 60.0)
    assert demo.zone_name(5) == "5 (row 1, column 1)"


def test_the_display_draws_the_grid_and_lights_a_zone(demo):
    pytest.importorskip("matplotlib")
    display = demo.Display(("A", "B", "C", "D"), backend="Agg")
    try:
        probabilities = np.array([0.02, 0.05, 0.08, 0.03, 0.05, 0.62, 0.1, 0.05])
        result = demo.Result(1, "ok", 0.0, "ABC", 5, 0.62, probabilities, wait_s=0.1)
        display.show_single(result)
        display.refresh({"A": "ok", "B": "lost", "C": "ok", "D": "no data"}, "status")
        assert display.big.get_text() == "zone 5" and not display.outline.get_visible()
        assert len(display.cells) == 8 and display.glow[5].get_alpha() == pytest.approx(0.08 + 0.85 * 0.62)
        display.show_double(demo.Double(1, 2, 0.3, 5, 0.8, probabilities), result)
        assert display.outline.get_visible() and display.outline.get_xy() == (40.0, 40.0)
        assert display.boards["B"].get_facecolor()[:3] != display.boards["A"].get_facecolor()[:3]
    finally:
        display.close()


# --------------------------------------------------------------------------- the serial source


def encode_chunk(chunk):
    """The bytes that a board sends for one chunk: the IMU frames, the audio block, then the sync frame."""
    import struct

    from touchwood import protocol

    out = []
    offsets = np.concatenate(([0], np.cumsum(chunk.imu_frame_len.astype(int))))
    for k in range(len(chunk.imu_frame_seq)):
        payload = (
            struct.pack("<I", int(chunk.imu_frame_timestamp[k]))
            + chunk.imu[offsets[k] : offsets[k + 1]].astype("<i2").tobytes()
        )
        out.append(
            protocol.encode(protocol.TYPE_IMU, int(chunk.imu_frame_seq[k]), payload, int(chunk.imu_frame_overrun[k]))
        )
    payload = struct.pack("<I", int(chunk.audio_timestamp[0])) + chunk.audio.astype("<i2").tobytes()
    out.append(protocol.encode(protocol.TYPE_AUDIO, int(chunk.seq[0]), payload))
    for k in range(len(chunk.sync_seq)):
        payload = protocol.SYNC.pack(
            int(chunk.sync_block[k]),
            int(chunk.sync_end_ticks[k]),
            int(chunk.sync_frame[k]),
            int(chunk.sync_sof_ticks[k]),
        )
        out.append(protocol.encode(protocol.TYPE_SYNC, int(chunk.sync_seq[k]), payload))
    return b"".join(out)


class FakeReader:
    """The part of `record.BoardReader` that `SerialSource` uses, fed with the bytes of a recorded take."""

    def __init__(self, name, port):
        import threading

        from touchwood.protocol import Decoder
        from touchwood.recording import Take

        self.name, self.port = name, port
        self.lock = threading.Lock()
        self.decoder = Decoder()
        self.take = Take()
        self.info = ""
        self.alive = True
        self.error = None

    def start(self):
        pass

    def start_take(self):
        pass

    def feed(self, data, host):
        from touchwood.protocol import TYPE_INFO
        from touchwood.recording import consume_frame

        with self.lock:
            for frame in self.decoder.feed(data):
                if frame.kind == TYPE_INFO:
                    self.info = frame.text()
                else:
                    consume_frame(self.take, frame, host)

    def close(self):
        self.alive = False


class Pump:
    """Feeds fake readers from a replay. Its `clock` moves to the next block each time the source asks for the time."""

    def __init__(self, demo, files, events=(), log=print):
        from touchwood.protocol import TYPE_INFO, encode

        self.items = list(live.take_chunks(files)[0])
        self.position = 0
        self.t0 = self.items[0][0]
        self.readers = {}
        self.schedule = sorted(events)  # (seconds, "lose" or "return", board)
        self.blocked = set()
        self.source = demo.SerialSource({b: f"/fake/{b}" for b in files}, log=log, clock=self.clock)
        self.source.record = type("Record", (), {"BoardReader": self.reader})
        self.info = {b: encode(TYPE_INFO, 0, b"touchwood acquisition v1; imu_fs=1000") for b in files}

    def reader(self, name, port):
        if name in self.blocked:
            raise OSError("no such device")
        reader = FakeReader(name, port)
        reader.feed(self.info[name], self.now)
        self.readers[name] = reader
        return reader

    now = 0.0

    def clock(self):
        while self.schedule and self.schedule[0][0] + self.t0 <= self.now:
            _, action, board = self.schedule.pop(0)
            if action == "lose":
                self.blocked.add(board)
                self.readers[board].error = OSError("device unplugged")
            else:
                self.blocked.discard(board)
        if self.position >= len(self.items):
            self.source.stop()
            return self.now + 1.0
        host, board, chunk = self.items[self.position]
        self.position += 1
        self.now = host
        reader = self.readers.get(board)
        if reader is not None and board not in self.blocked and reader.error is None:
            reader.feed(encode_chunk(chunk), host)
        return host


def run_serial(demo, files, events=()):
    lines = []
    pump = Pump(demo, files, events, lines.append)
    for name in files:
        assert pump.source.open(name)
    model = small_model(demo)
    session = demo.Session(demo.Classifier(model, warmup=2), None, log=lines.append)
    engine = live.LiveEngine(("A", "B", "C"))
    demo.run(pump.source, engine, session, None, log=lines.append)
    return engine, session, lines


def test_the_serial_source_gives_the_taps_of_the_recorded_boards(demo, tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    engine, session, lines = run_serial(demo, files)
    assert engine.counts["taps"] == len(TAP_SECONDS)
    assert [r.state for r, _ in session.results] == ["warm-up"] * 2 + ["ok"] * (len(TAP_SECONDS) - 2)
    # The taps at 3.0 s and 3.35 s are the statistics. The taps at 6.5 s and 6.9 s are the only pair left.
    assert sum("double (taps" in line for line in lines) == 1
    assert engine.notes == []


def test_a_board_that_is_unplugged_and_comes_back_does_not_stop_the_demonstration(demo, tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    # Board C is unplugged after the second tap. Its port opens again 1.4 s later, and the board needs 2 s to warm up.
    events = [(4.2, "lose", "C"), (5.6, "return", "C")]
    engine, session, lines = run_serial(demo, files, events)
    assert any("board C: lost" in line for line in lines) and any("board C: back" in line for line in lines)
    assert any("board C: new stream" in note for note in engine.notes)
    assert engine.counts["taps"] == len(TAP_SECONDS)
    boards = [tuple(sorted(r.tap.boards)) for r, _ in session.results]
    assert boards[:2] == [("A", "B", "C")] * 2
    assert ("A", "B") in boards[2:5] and boards[-1] == ("A", "B", "C")
    assert all(r.state != "ignored" for r, _ in session.results)


# --------------------------------------------------------------------------- session 2


BOARDS = ("A", "B", "C")
REPLAY_START, REPLAY_SECONDS = 20.0, 100.0


def link_take(source_directory: Path, destination: Path, label_part: str) -> Path:
    """Link the files of one take (npz, labels and the session log) into a folder. Session 2 stays read only."""
    destination.mkdir(parents=True, exist_ok=True)
    for path in source_directory.iterdir():
        wanted = label_part in path.name and path.suffix in {".npz", ".csv"} or path.name == "takes.csv"
        if wanted and not (destination / path.name).exists():
            (destination / path.name).symlink_to(path)
    return destination


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    """Pass 3 of session 2: the offline loader, and the engine on a replay of 100 s of the take."""
    root = tmp_path_factory.mktemp("session_two")
    folder = link_take(RAW / SESSION, root / "s2", "sequence_pass3")
    raw, labels = load_recordings(root, boards=BOARDS, session="s2")
    files = live.group_takes(sorted(folder.glob("*sequence_pass3*.npz")))[0]
    files = {b: p for b, p in files.items() if b in BOARDS}
    chunks, first, stop = live.take_chunks(files, REPLAY_START, REPLAY_SECONDS)
    engine = live.LiveEngine(BOARDS)
    taps = []
    for host, board, chunk in chunks:
        taps += engine.ingest({board: chunk}, host)
    with (folder / "sequence_pass3_2taps_rowmajor_labels.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "root": root,
        "raw": raw,
        "labels": labels,
        "files": files,
        "first": first,
        "stop": stop,
        "engine": engine,
        "taps": taps,
        "rows": rows,
    }


def matched_taps(replay):
    """Pairs (live tap, row of the offline dataset): the labelled tap with the nearest onset on board A."""
    rows, first = replay["rows"], replay["first"]
    onsets = np.array([float(row["onset_A"]) for row in rows])
    low = live.BLOCK * first["A"] + live.WARMUP_S * live.FS
    high = live.BLOCK * replay["stop"]["A"] - 0.25 * live.FS
    eligible = np.flatnonzero((onsets >= low) & (onsets <= high))
    used, pairs = set(), []
    for tap in replay["taps"]:
        sample = tap.boards["A"].onset + live.BLOCK * first["A"]
        j = int(np.argmin(np.abs(onsets - sample)))
        if abs(onsets[j] - sample) <= 480 and j not in used:
            used.add(j)
            pairs.append((tap, j))
    return pairs, eligible


@needs_session
def test_the_replay_finds_the_labelled_taps(replay):
    pairs, eligible = matched_taps(replay)
    found = len({j for _, j in pairs} & set(eligible.tolist()))
    assert len(replay["rows"]) == len(replay["raw"]["y"])  # the offline loader keeps every labelled tap
    assert found / len(eligible) >= 0.95, (found, len(eligible))
    # Taps that no label has: the setup taps before the tapping period and the slips of the operator.
    assert len(replay["taps"]) - len(pairs) <= 0.08 * len(eligible)
    assert {tap.source for tap in replay["taps"]} == {"sync_frames"}


@needs_session
def test_live_features_equal_the_offline_features_of_the_same_taps(replay):
    """The onsets, the windows, the features and the time differences of the live and the offline path.

    Both paths use the same pickers, windows and features. They differ in the clock fits (the newest 12 s
    against the whole take) and in the centre of the onset search. The numbers that this test measures
    are in `host/RESULTS.md`, section "Live demonstration".
    """
    raw, first = replay["raw"], replay["first"]
    pairs, eligible = matched_taps(replay)
    offline_on = {b: np.array([float(row[f"onset_{b}"]) for row in replay["rows"]]) for b in BOARDS}
    onset_difference = {b: [] for b in BOARDS}
    identical, audio_equal, imu_equal, imu_total = 0, 0, 0, 0
    time_difference = []
    for tap, j in pairs:
        if j not in eligible:
            continue
        shifts = {b: tap.boards[b].onset + live.BLOCK * first[b] - offline_on[b][j] for b in BOARDS}
        for b in BOARDS:
            onset_difference[b].append(shifts[b])
        same = all(abs(shifts[b]) < 0.01 for b in BOARDS)
        identical += same
        for b in BOARDS:
            whole = np.rint(tap.boards[b].onset + live.BLOCK * first[b])
            if whole == np.rint(offline_on[b][j]):
                # The same rounded onset gives the same window, and the same features to the last bit.
                np.testing.assert_array_equal(tap.boards[b].audio_window, raw[f"audio_{b}"][j])
                np.testing.assert_array_equal(tap.boards[b].audio, audio_features(raw[f"audio_{b}"][j][None])[0])
                audio_equal += 1
                if tap.boards[b].imu is not None:
                    imu_total += 1
                    imu_equal += bool(np.array_equal(tap.boards[b].imu_window, raw[f"imu_{b}"][j]))
        offline_t = np.array([raw[f"t_{b}"][j] for b in BOARDS])
        live_t = np.array([tap.boards[b].time_ms for b in BOARDS])
        time_difference.append((live_t - live_t[0]) - (offline_t - offline_t[0]))
    n = len(time_difference)
    assert n >= 0.95 * len(eligible)
    shifts = np.abs(np.concatenate([onset_difference[b] for b in BOARDS]))
    assert (shifts < 0.01).mean() >= 0.80, "share of identical onsets"
    assert (shifts <= 1.0).mean() >= 0.95, "share of onsets within one sample (0.0625 ms)"
    assert identical >= 0.7 * n
    assert imu_equal >= 0.9 * imu_total, "the IMU window of an identical onset"
    difference = np.abs(np.array(time_difference))[:, 1:]
    assert np.median(difference) < 0.005, "median time difference error (ms)"
    assert np.percentile(difference, 95) < 0.1, "95th percentile of the time difference error (ms)"


def offline_taps(replay, rows):
    """The offline taps of `rows` as `live.Tap` objects: the same classifier code then runs on them."""
    raw = replay["raw"]
    taps = []
    for number, j in enumerate(rows, start=1):
        parts = {}
        for b in BOARDS:
            parts[b] = live.BoardTap(
                float("nan"),
                float(raw[f"t_{b}"][j]),
                raw[f"audio_{b}"][j],
                audio_features(raw[f"audio_{b}"][j][None])[0],
                raw[f"imu_{b}"][j],
                imu_features(raw[f"imu_{b}"][j][None])[0],
                float("nan"),
            )
        host = float(raw["t_A"][j]) / 1000.0
        taps.append(live.Tap(parts, host, host, host, 0.0, "sync_frames", float("nan"), (), number))
    return taps


@pytest.fixture(scope="module")
def adaptation(demo, tmp_path_factory):
    """A model of session 2 without pass 3, and statistics that start from 64 taps of pass 5 (8 in each zone)."""
    if not (RAW / SESSION).is_dir():
        pytest.skip("session 2 is not in the data directory")
    model = demo.train_model(
        RAW, BOARDS, selection=False, exclude_takes=("sequence_pass3",), minimum_boards=3, log=lambda text: None
    )
    root = tmp_path_factory.mktemp("session_two_calibration")
    link_take(RAW / SESSION, root / "s2", "sequence_pass5")
    raw, labels = load_recordings(root, boards=BOARDS, session="s2")
    zone = np.array([S.zone_of_label(labels[y], S.POINT_GRID, (4, 2)) for y in raw["y"]])
    generator = np.random.default_rng(0)
    chosen = generator.permutation(
        np.concatenate([generator.choice(np.flatnonzero(zone == z), 8, replace=False) for z in range(8)])
    )
    classifier = demo.Classifier(model, warmup=8)
    taps = offline_taps({"raw": raw}, chosen)
    classifier.calibrate(
        [(int(zone[j]), classifier.vectors(tap)) for j, tap in zip(chosen, taps)], False, log=lambda text: None
    )
    return classifier


@needs_session
def test_the_replay_accuracy_is_near_the_offline_accuracy(replay, adaptation, demo):
    """The same classifier on the live taps and on the offline taps of the same part of the take.

    Both start from the same statistics (64 calibration taps of pass 5), and the model has not seen
    pass 3. The offline reference classifies the labelled taps of the part in time order with the
    features of `load_recordings`. The replay classifies the taps that the engine found, and scores them
    against the labels (`score_against_labels`).
    """
    labels, raw = replay["labels"], replay["raw"]
    zone = np.array([S.zone_of_label(labels[y], S.POINT_GRID, (4, 2)) for y in raw["y"]])
    _, eligible = matched_taps(replay)
    eligible = eligible[np.argsort(raw["t_A"][eligible])]

    offline = adaptation.clone()
    offline_results = []
    for tap, j in zip(offline_taps(replay, eligible), eligible):
        result = offline.process(tap)
        offline_results.append((result, offline.pair(result), j))
    offline_single = np.mean([r.zone == zone[j] for r, _, j in offline_results])

    live_classifier = adaptation.clone()
    session = demo.Session(live_classifier, log=lambda text: None)
    for tap in replay["taps"]:
        session.on_tap(tap)
    score = demo.score_against_labels(session.results, replay["rows"], replay["first"], replay["stop"])
    print(
        f"offline single {100 * offline_single:.1f} %, replay single {score['single_accuracy']:.1f} % "
        f"on {score['single_taps']} taps, replay double {score['double_accuracy']:.1f} %, "
        f"recall {score['recall']:.1f} %, extra {score['extra']}, latency median {score['latency_median_ms']:.0f} ms"
    )
    assert score["recall"] >= 95.0
    assert score["single_accuracy"] >= 100 * offline_single - 5.0
    # The takes visit the table row by row, so the running statistics follow the row (see "Online update of the
    # statistics" in RESULTS.md). The accuracy is low for both paths, but far above chance (12.5 %).
    assert score["single_accuracy"] > 40.0
    assert score["latency_median_ms"] < 250 and score["latency_max_ms"] < 400


@needs_session
def test_a_noise_take_gives_no_taps(replay, tmp_path):
    """Speech and objects that are put down give few events and almost no taps ("Tap detection")."""
    folder = tmp_path / "s2"
    folder.mkdir()
    for board in BOARDS:
        for path in (RAW / SESSION).glob(f"{board}_noise_speech_*.npz"):
            (folder / path.name).symlink_to(path)
    files = live.group_takes(sorted(folder.glob("*.npz")))[0]
    chunks, _, _ = live.take_chunks(files)
    taps = run_engine(live.LiveEngine(BOARDS), chunks)
    assert taps == []  # 189 events pass the 15 dB detector, the 40 dB gate keeps none
