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
def demonstration():
    path = HOST / "scripts" / "live_demonstration.py"
    specification = importlib.util.spec_from_file_location("live_demonstration", path)
    module = importlib.util.module_from_spec(specification)
    sys.modules["live_demonstration"] = module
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


def test_a_ring_keeps_only_the_newest_samples_of_an_input_larger_than_itself():
    ring = live.Ring(100, np.int16, align=8)
    ring.append(np.arange(37, dtype=np.int16))
    ring.append(np.arange(37, 1037, dtype=np.int16))  # ten times the size that the ring keeps
    assert ring.end == 1037 and ring.start % 8 == 0 and 0 < ring.n <= 100
    np.testing.assert_array_equal(ring.get(ring.start, ring.end), np.arange(ring.start, 1037))
    ring.append(np.arange(1037, 1077, dtype=np.int16))  # the ring goes on as before
    np.testing.assert_array_equal(ring.get(1000, 1077), np.arange(1000, 1077))
    wide = live.Ring(10, np.int16, width=6)
    wide.append(np.arange(180, dtype=np.int16).reshape(30, 6))
    assert wide.end == 30 and wide.n == 10 and wide.get(25, 30).shape == (5, 6)


def merge_chunks(chunks):
    """One chunk with the frames of several chunks of one board, as a stalled loop reads them."""
    import dataclasses

    names = [f.name for f in dataclasses.fields(live.Chunk) if f.name != "info"]
    return live.Chunk(**{n: np.concatenate([getattr(c, n) for c in chunks]) for n in names}, info=chunks[0].info)


def test_the_engine_survives_a_chunk_of_30_s_and_finds_the_later_taps(tmp_path):
    """A fit of the models in the main loop stalls the reading. The next read returns 30 s of every board."""
    seconds = [3.0, 3.4, 20.0, 31.0, 31.4, 33.0, 36.5, 36.9, 38.0]
    centres = [(20, 20), (20, 20), (100, 60), (60, 20), (60, 20), (140, 20), (30, 60), (30, 60), (110, 50)]
    files, _ = simulated_take(tmp_path, seconds, centres)
    items = list(live.take_chunks(files)[0])
    start = items[0][0]
    engine = live.LiveEngine(("A", "B", "C"))
    taps = []
    before = [item for item in items if item[0] < start + 5.0]
    stalled = [item for item in items if start + 5.0 <= item[0] < start + 35.0]
    after = [item for item in items if item[0] >= start + 35.0]
    for host, board, chunk in before:
        taps += engine.ingest({board: chunk}, host)
    assert stalled and stalled[-1][0] - stalled[0][0] > 29.0
    merged = {b: merge_chunks([c for _, board, c in stalled if board == b]) for b in "ABC"}
    assert all(len(chunk.audio) > 25 * live.FS for chunk in merged.values())
    taps += engine.ingest(merged, stalled[-1][0])
    for host, board, chunk in after:
        taps += engine.ingest({board: chunk}, host)
    late = [tap for tap in taps if tap.host_time - start > 35.5]
    assert len(late) == 3 and all(sorted(tap.boards) == ["A", "B", "C"] for tap in late)
    assert engine.streams["A"].audio.n <= 2 * int(live.KEEP_S * live.FS)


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


def test_a_board_without_sync_frames_never_takes_part(tmp_path):
    delays = {b: np.zeros(3) for b in "ABC"}
    fields = simulate_take(np.random.default_rng(1), np.array([3.0, 5.0, 6.5]), delays, imu_offset_ms=50, sync=False)
    write_take(tmp_path, "s", "take", "120000", fields)
    files = {b: tmp_path / "s" / f"{b}_take_120000.npz" for b in "ABC"}
    chunks, _, _ = live.take_chunks(files)
    engine = live.LiveEngine(("A", "B", "C"))
    taps, last = [], 0.0
    for host, board, chunk in chunks:
        taps += engine.ingest({board: chunk}, host)
        last = host
    # A board is ready after 2 s of audio and 8 sync frames: without sync frames it stays in warm-up.
    assert taps == []
    assert engine.status(last) == {"A": "warming up", "B": "warming up", "C": "warming up"}


def test_clocks_that_do_not_align_put_all_boards_on_the_host_arrival_time(tmp_path, monkeypatch):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    monkeypatch.setattr(live, "usable", lambda clocks, residuals: ["board A: forced for the test"])
    chunks, _, _ = live.take_chunks(files)
    engine = live.LiveEngine(("A", "B", "C"))
    taps = run_engine(engine, chunks)
    assert len(taps) == len(TAP_SECONDS)
    assert {tap.source for tap in taps} == {"host_arrival_time"}
    assert engine.timebase.reasons == ["board A: forced for the test"]


def test_taps_of_one_take_are_grouped_by_stamp(tmp_path):
    for stamp in ("120000", "110000"):
        for board in "AB":
            (tmp_path / f"{board}_label_{stamp}.npz").touch()
    takes = live.group_takes(sorted(tmp_path.glob("*.npz")))
    assert [sorted(t) for t in takes] == [["A", "B"], ["A", "B"]]
    assert takes[0]["A"].name.endswith("110000.npz")


# --------------------------------------------------------------------------- features and classifier


def test_the_live_feature_vector_has_the_columns_of_the_sweep_matrix(demonstration):
    dataset = make_dataset(boards=("A", "B", "C"))
    for subset in (("A", "B", "C"), ("B", "C"), ("A", "C")):
        data = dataset.for_configuration(S.Configuration(subset, "both", True, (4, 2), "rf"))
        vectors = demonstration.feature_vector(subset, dataset.audio, dataset.imu, dataset.times)
        np.testing.assert_allclose(vectors[data.rows], data.matrix[data.rows], equal_nan=True)


def test_subsets_have_at_least_two_boards_and_the_largest_comes_first(demonstration):
    assert demonstration.subsets_of(("A", "B", "C")) == [("A", "B", "C"), ("A", "B"), ("A", "C"), ("B", "C")]
    assert demonstration.subsets_of(("A", "B", "C"), 3) == [("A", "B", "C")]
    assert len(demonstration.subsets_of(tuple("ABCD"))) == 11


def small_model(demonstration, boards=("A", "B", "C"), n_per_zone=30, seed=0, minimum=2):
    """A model of random features that depend a little on the zone. It is not a result."""
    transfer = demonstration.load_script("session_transfer")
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
    for subset in demonstration.subsets_of(boards, minimum):
        matrix = demonstration.source_matrix(source, subset)
        estimators["".join(subset)] = transfer.fit_sklearn(matrix, y, "rf", parameters, np.arange(len(y)), 0)
    return {
        "format": demonstration.MODEL_FORMAT,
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


def test_the_first_taps_give_the_statistics_and_are_not_classified(demonstration):
    classifier = demonstration.Classifier(small_model(demonstration), warmup=4)
    results = [classifier.process(fake_tap(i, i * 2.0, i % 8)) for i in range(6)]
    assert [r.state for r in results] == ["warm-up"] * 4 + ["ok"] * 2
    assert [r.statistics for r in results[:5]] == [0, 1, 2, 3, 4]
    assert classifier.taps_in_statistics == 6
    assert results[4].boards == "ABC" and results[4].probabilities.sum() == pytest.approx(1.0)


def test_each_tap_is_classified_with_the_statistics_of_the_taps_before_it(demonstration):
    transfer = demonstration.load_script("session_transfer")
    classifier = demonstration.Classifier(small_model(demonstration), warmup=3)
    taps = [fake_tap(i, i * 2.0, (i * 3) % 8) for i in range(8)]
    vectors = [
        demonstration.feature_vector(("A", "B", "C"), *demonstration.tap_arrays(t, ("A", "B", "C")))[0] for t in taps
    ]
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


def test_two_taps_less_than_0_6_s_apart_are_a_double_tap_with_the_mean_probability(demonstration):
    classifier = demonstration.Classifier(small_model(demonstration), warmup=2)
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


def test_a_board_that_does_not_hear_the_tap_leaves_the_model_of_the_other_boards(demonstration):
    classifier = demonstration.Classifier(small_model(demonstration), warmup=3)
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


def test_the_calibration_asks_each_zone_the_same_number_of_times_in_random_order(demonstration):
    import random

    calibration = demonstration.Calibration(4, random.Random(1))
    assert sorted(calibration.targets) == sorted(list(range(8)) * 4)
    assert calibration.targets != sorted(calibration.targets)
    assert calibration.target == calibration.targets[0] and not calibration.done
    calibration.add({"ABC": np.zeros(3)})
    calibration.undo()
    assert len(calibration.entries) == 0


def test_the_sequential_calibration_asks_zone_after_zone(demonstration):
    calibration = demonstration.Calibration(4, sequential=True)
    assert calibration.targets == [zone for zone in range(8) for _ in range(4)]
    assert demonstration.parse_arguments(
        ["--ports", "A=x", "--calibration", "4", "--sequential-calibration"]
    ).sequential_calibration
    with pytest.raises(SystemExit):
        demonstration.parse_arguments(["--ports", "A=x", "--sequential-calibration"])
    assert not demonstration.parse_arguments(["--ports", "A=x"]).sequential_calibration


def test_the_calibration_gives_the_first_statistics_and_may_fit_again_with_weight_10(demonstration, monkeypatch):
    model = small_model(demonstration)
    classifier = demonstration.Classifier(model, warmup=8)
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


def test_the_session_prompts_the_calibration_then_classifies(demonstration):
    import random

    model = small_model(demonstration)
    classifier = demonstration.Classifier(model, warmup=4)
    lines = []
    session = demonstration.Session(
        classifier, demonstration.Calibration(1, random.Random(2)), refit=False, log=lines.append
    )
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


def taps_in_zones(count, boards=("A", "B", "C"), first=0):
    return [fake_tap(first + i, (first + i) * 2.0, i % 8, boards=boards, seed=50) for i in range(count)]


def calibration_entries(classifier, count=16, boards=("A", "B", "C")):
    taps = taps_in_zones(count, boards, first=1000)
    return [(i % 8, classifier.vectors(tap)) for i, tap in enumerate(taps)]


def test_without_a_calibration_the_statistics_stop_after_the_limit(demonstration):
    classifier = demonstration.Classifier(small_model(demonstration), warmup=2, limit=5)
    results = [classifier.process(tap) for tap in taps_in_zones(9)]
    assert classifier.counts["ABC"] == 5
    assert [r.state for r in results] == ["warm-up"] * 2 + ["ok"] * 7  # the taps are classified after the limit
    frozen = classifier.statistics["ABC"].mean.copy()
    classifier.process(fake_tap(99, 300.0, 3))
    np.testing.assert_array_equal(classifier.statistics["ABC"].mean, frozen)
    assert demonstration.STATISTICS_TAPS == 64


def test_after_a_calibration_the_statistics_are_fixed_unless_they_are_running(demonstration):
    model = small_model(demonstration)
    fixed = demonstration.Classifier(model, warmup=4)
    entries = calibration_entries(fixed)
    fixed.calibrate_statistics(entries)
    mean = fixed.statistics["ABC"].mean.copy()
    assert fixed.frozen and fixed.counts["ABC"] == 16
    for tap in taps_in_zones(20, first=2000):
        assert fixed.process(tap).state == "ok"
    assert fixed.counts["ABC"] == 16
    np.testing.assert_array_equal(fixed.statistics["ABC"].mean, mean)
    running = demonstration.Classifier(model, warmup=4, running=True)
    running.calibrate_statistics(entries)
    assert not running.frozen
    for tap in taps_in_zones(20, first=2000):
        running.process(tap)
    assert running.counts["ABC"] == 36 and not np.array_equal(running.statistics["ABC"].mean, mean)


def test_a_subset_with_too_few_taps_keeps_updating_after_the_calibration(demonstration):
    classifier = demonstration.Classifier(small_model(demonstration), warmup=4)
    classifier.calibrate_statistics(calibration_entries(classifier, 8, boards=("A", "B")))
    assert classifier.counts == {"ABC": 0, "AB": 8, "AC": 0, "BC": 0}
    for tap in taps_in_zones(6, first=2000):
        classifier.process(tap)
    # The models that have the calibration stay fixed. The ones without calibration warm up with the taps.
    assert classifier.counts == {"ABC": 4, "AB": 8, "AC": 4, "BC": 4}


def test_the_command_r_brings_back_the_statistics_of_the_calibration(demonstration):
    classifier = demonstration.Classifier(small_model(demonstration), warmup=4, running=True)
    assert "start again" in classifier.restart_statistics()
    assert classifier.counts["ABC"] == 0 and classifier.statistics["ABC"] is None
    classifier.calibrate_statistics(calibration_entries(classifier))
    mean = classifier.statistics["ABC"].mean.copy()
    for round_ in range(2):  # the copy of the calibration is not changed by the taps or by the restore
        for tap in taps_in_zones(10, first=3000 + 100 * round_):
            classifier.process(tap)
        assert classifier.counts["ABC"] == 26
        assert "calibration are back" in classifier.restart_statistics()
        assert classifier.counts["ABC"] == 16
        np.testing.assert_array_equal(classifier.statistics["ABC"].mean, mean)


def test_the_calibration_asks_for_the_largest_set_of_boards_that_deliver_data(demonstration):
    import random

    classifier = demonstration.Classifier(small_model(demonstration), warmup=4)
    lines = []
    session = demonstration.Session(classifier, demonstration.Calibration(1, random.Random(2)), log=lines.append)
    assert session.required_key() == "ABC"
    session.live_boards = ("A", "B")  # board C is missing or has dropped
    assert session.required_key() == "AB"
    for i in range(8):
        result, _ = session.on_tap(fake_tap(i, i * 2.0, session.calibration.target, boards=("A", "B")))
        assert result.state == "calibration"
    assert not session.calibrating and classifier.counts == {"ABC": 0, "AB": 8, "AC": 0, "BC": 0}
    assert any("calibration done with 8 taps" in line for line in lines)
    result, _ = session.on_tap(fake_tap(20, 40.0, 3, boards=("A", "B")))
    assert result.state == "ok" and result.boards == "AB"
    session.live_boards = ("A",)
    assert session.required_key() is None


def test_a_tap_that_lacks_the_needed_boards_does_not_count_for_the_calibration(demonstration):
    import random

    session = demonstration.Session(
        demonstration.Classifier(small_model(demonstration), warmup=4),
        demonstration.Calibration(1, random.Random(2)),
        log=lambda text: None,
    )
    result, _ = session.on_tap(fake_tap(1, 1.0, 0, boards=("A", "B")))  # all three boards deliver data
    assert result.state == "ignored" and "needs the boards ABC" in result.message
    assert "type f" in result.message and session.calibration.entries == []


def test_the_command_f_finishes_the_calibration_with_the_taps_that_it_has(demonstration):
    import random

    classifier = demonstration.Classifier(small_model(demonstration), warmup=4)
    lines = []
    session = demonstration.Session(classifier, demonstration.Calibration(8, random.Random(2)), log=lines.append)
    for i in range(5):
        session.on_tap(fake_tap(i, i * 2.0, session.calibration.target))
    assert session.calibrating
    session.finish_calibration()
    assert not session.calibrating and classifier.counts["ABC"] == 5 and classifier.frozen
    assert any("finished early with 5" in line for line in lines)
    result, _ = session.on_tap(fake_tap(10, 30.0, 2))
    assert result.state == "ok"
    session.finish_calibration()  # nothing to finish: no effect


def test_the_command_f_skips_a_calibration_without_a_tap(demonstration):
    import random

    classifier = demonstration.Classifier(small_model(demonstration), warmup=4)
    session = demonstration.Session(classifier, demonstration.Calibration(8, random.Random(2)), log=lambda t: None)
    session.finish_calibration()
    assert not session.calibrating and not classifier.frozen and classifier.calibrated is None
    for tap in taps_in_zones(5):
        session.on_tap(tap)
    assert classifier.counts["ABC"] == 5  # the first taps give the statistics


def test_the_fit_after_the_calibration_runs_in_a_thread_and_the_taps_during_it_are_discarded(
    demonstration, monkeypatch
):
    import random
    import threading

    model = small_model(demonstration)
    classifier = demonstration.Classifier(model, warmup=4)
    lines = []
    session = demonstration.Session(
        classifier, demonstration.Calibration(1, random.Random(2)), refit=True, log=lines.append
    )
    release = threading.Event()
    original = classifier.transfer.fit_sklearn
    monkeypatch.setattr(classifier.transfer, "fit_sklearn", lambda *args: (release.wait(10), original(*args))[1])
    before = dict(classifier.estimators)
    try:
        for i in range(8):
            session.on_tap(fake_tap(i, i * 2.0, session.calibration.target))
        assert session.fitting and "Fitting the models" in session.prompt()
        counts = dict(classifier.counts)
        result, double = session.on_tap(fake_tap(50, 60.0, 1))
        assert (result.state, double) == ("discarded", None) and session.results == []
        assert classifier.counts == counts  # the tap does not change the statistics
        session.poll()
        assert session.fitting and classifier.estimators == before  # the old models still work
        release.set()
        session._thread.join(30)
    finally:
        release.set()
    session.poll()
    assert not session.fitting and all(classifier.estimators[k] is not before[k] for k in before)
    assert session.take_fit_ended() and not session.take_fit_ended()  # the flag is true once
    assert any("the models are fitted again, 1 taps were discarded" in line for line in lines)
    assert session.on_tap(fake_tap(51, 70.0, 1))[0].state == "ok"


def test_a_fit_that_fails_leaves_the_models_in_place(demonstration, monkeypatch):
    import random

    classifier = demonstration.Classifier(small_model(demonstration), warmup=4)
    lines = []
    session = demonstration.Session(classifier, demonstration.Calibration(1, random.Random(2)), True, lines.append)

    def broken(*args):
        raise MemoryError("no memory")

    monkeypatch.setattr(classifier.transfer, "fit_sklearn", broken)
    before = dict(classifier.estimators)
    for i in range(8):
        session.on_tap(fake_tap(i, i * 2.0, session.calibration.target))
    session._thread.join(30)
    session.poll()
    assert not session.fitting and classifier.estimators == before
    assert any("the fit failed (MemoryError: no memory)" in line for line in lines)


def test_zone_centres_and_names(demonstration):
    assert demonstration.zone_centre_cm(0) == (20.0, 20.0)
    assert demonstration.zone_centre_cm(7) == (140.0, 60.0)
    assert demonstration.zone_name(5) == "5 (row 1, column 1)"


def test_the_display_draws_the_grid_and_lights_a_zone(demonstration):
    pytest.importorskip("matplotlib")
    display = demonstration.Display(("A", "B", "C", "D"), backend="Agg")
    try:
        probabilities = np.array([0.02, 0.05, 0.08, 0.03, 0.05, 0.62, 0.1, 0.05])
        result = demonstration.Result(1, "ok", 0.0, "ABC", 5, 0.62, probabilities, wait_s=0.1)
        display.show_single(result)
        display.refresh({"A": "ok", "B": "lost", "C": "ok", "D": "no data"}, "status")
        assert display.big.get_text() == "zone 5" and not display.outline.get_visible()
        assert len(display.cells) == 8 and display.glow[5].get_alpha() == pytest.approx(0.08 + 0.85 * 0.62)
        display.show_double(demonstration.Double(1, 2, 0.3, 5, 0.8, probabilities), result)
        assert display.outline.get_visible() and display.outline.get_xy() == (40.0, 40.0)
        assert display.boards["B"].get_facecolor()[:3] != display.boards["A"].get_facecolor()[:3]
    finally:
        display.close()


def test_a_message_in_the_window_goes_away_after_its_time_and_after_a_fit(demonstration, monkeypatch):
    pytest.importorskip("matplotlib")
    clock = {"now": 100.0}
    monkeypatch.setattr(demonstration.time, "monotonic", lambda: clock["now"])
    display = demonstration.Display(("A", "B", "C"), backend="Agg")
    try:
        display.show_text("tap not used", "heard by AB")
        display.refresh({}, "status")
        assert display.big.get_text() == "tap not used"
        clock["now"] += demonstration.RESULT_HOLD_S - 0.5
        display.refresh({}, "status")
        assert display.big.get_text() == "tap not used"  # the message stays for its time
        clock["now"] += 1.0
        display.refresh({}, "status")
        assert display.big.get_text() == "" and display.small.get_text() == ""
        display.show_text("refitting", "the taps are discarded", hold=60.0)
        display.clear_result()  # the loop does this when the fit ends
        assert display.big.get_text() == "" and display._lit_until == 0.0
    finally:
        display.close()


def test_window_texts_with_dollar_signs_draw_as_plain_text(demonstration):
    pytest.importorskip("matplotlib")
    display = demonstration.Display(("A", "B", "C"), backend="Agg")
    try:
        # An error message can hold "$...$", which matplotlib reads as math and cannot always draw.
        display.show_text("error a $\\frac$ b", "b $\\frac$ c")
        display.refresh({}, "last error: a $\\frac$ b")
        display.fig.canvas.draw()
    finally:
        display.close()


def test_the_calibration_boards_are_the_boards_with_microphone_and_imu_features(demonstration, tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS[:3], TAP_CENTRES[:3])
    engine = live.LiveEngine(("A", "B", "C"))
    last = 0.0
    for host, board, chunk in live.take_chunks(files)[0]:
        if board == "C":  # board C streams audio and sync frames, but no IMU
            chunk.imu = np.empty((0, 6), np.int16)
            for name in ("imu_frame_seq", "imu_frame_len", "imu_frame_timestamp"):
                setattr(chunk, name, np.empty(0, np.uint32))
            chunk.imu_frame_overrun = np.empty(0, bool)
        engine.ingest({board: chunk}, host)
        last = host
    assert engine.status(last) == {"A": "ok", "B": "ok", "C": "no IMU"}
    assert engine.usable_boards(last) == ("A", "B", "C")  # the engine still hears board C
    assert demonstration.live_boards(engine, last) == ("A", "B")
    import random

    session = demonstration.Session(
        demonstration.Classifier(small_model(demonstration), warmup=4), demonstration.Calibration(1, random.Random(2))
    )
    session.live_boards = demonstration.live_boards(engine, last)
    assert session.required_key() == "AB"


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

    def __init__(self, demonstration, files, events=(), log=print):
        from touchwood.protocol import TYPE_INFO, encode

        self.items = list(live.take_chunks(files)[0])
        self.position = 0
        self.t0 = self.items[0][0]
        self.readers = {}
        self.schedule = sorted(events)  # (seconds, "lose" or "return", board)
        self.blocked = set()
        self.source = demonstration.SerialSource({b: f"/fake/{b}" for b in files}, log=log, clock=self.clock)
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


def run_serial(demonstration, files, events=(), prepare=None, display=None, csv_path=None):
    """Run the main loop on fake serial ports. `prepare(engine, session)` may change them before the run."""
    lines = []
    pump = Pump(demonstration, files, events, lines.append)
    for name in files:
        assert pump.source.open(name)
    model = small_model(demonstration)
    session = demonstration.Session(demonstration.Classifier(model, warmup=2), None, log=lines.append)
    engine = live.LiveEngine(("A", "B", "C"))
    if prepare is not None:
        prepare(engine, session)
    demonstration.run(pump.source, engine, session, display, log=lines.append, csv_path=csv_path)
    return engine, session, lines


def test_the_serial_source_gives_the_taps_of_the_recorded_boards(demonstration, tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    engine, session, lines = run_serial(demonstration, files)
    assert engine.counts["taps"] == len(TAP_SECONDS)
    assert [r.state for r, _ in session.results] == ["warm-up"] * 2 + ["ok"] * (len(TAP_SECONDS) - 2)
    # The taps at 3.0 s and 3.35 s are the statistics. The taps at 6.5 s and 6.9 s are the only pair left.
    assert sum("double (taps" in line for line in lines) == 1
    assert engine.notes == []


def test_a_board_that_is_unplugged_and_comes_back_does_not_stop_the_demonstration(demonstration, tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    # Board C is unplugged after the second tap. Its port opens again 1.4 s later, and the board needs 2 s to warm up.
    events = [(4.2, "lose", "C"), (5.6, "return", "C")]
    engine, session, lines = run_serial(demonstration, files, events)
    assert any("board C: lost" in line for line in lines) and any("board C: back" in line for line in lines)
    assert any("board C: new stream" in note for note in engine.notes)
    assert engine.counts["taps"] == len(TAP_SECONDS)
    boards = [tuple(sorted(r.tap.boards)) for r, _ in session.results]
    assert boards[:2] == [("A", "B", "C")] * 2
    assert ("A", "B") in boards[2:5] and boards[-1] == ("A", "B", "C")
    assert all(r.state != "ignored" for r, _ in session.results)


def test_an_error_in_the_engine_is_logged_the_buffers_are_emptied_and_the_loop_goes_on(demonstration, tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    resets = []

    def break_the_engine(engine, session):
        original, calls = engine.ingest, {"n": 0}

        def ingest(chunks, now):
            calls["n"] += 1
            if calls["n"] == 600:  # about 3.5 s into the take, between two taps
                raise RuntimeError("a frame that the engine cannot read")
            return original(chunks, now)

        engine.ingest = ingest
        reset = engine.reset_all
        engine.reset_all = lambda: (resets.append(1), reset())

    engine, session, lines = run_serial(demonstration, files, prepare=break_the_engine)
    assert sum("detector: RuntimeError: a frame that the engine cannot read" in line for line in lines) == 1
    assert resets == [1]
    # The boards need 2 s to warm up again: the taps from 6.5 s on are found.
    assert 3 <= engine.counts["taps"] <= len(TAP_SECONDS)
    assert session.results[-1][0].tap.host_time > session.results[0][0].tap.host_time


class RecordingWindow:
    """A window that works and keeps the status lines and the calls that it gets."""

    open = True

    def __init__(self):
        self.lines, self.cleared, self.closed = [], 0, False

    def show_prompt(self, *args):
        pass

    def show_text(self, *args, **options):
        pass

    show_single = show_double = show_text

    def clear_result(self):
        self.cleared += 1

    def refresh(self, status, line):
        self.lines.append(line)

    def close(self):
        self.closed = True


def test_an_error_in_the_handling_of_a_tap_does_not_empty_the_engine_and_shows_in_the_window(demonstration, tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    resets = []

    def fail_on_third_tap(engine, session):
        original = session.on_tap

        def on_tap(tap):
            if tap.number == 3:
                raise ValueError("bad features")
            return original(tap)

        session.on_tap = on_tap
        reset = engine.reset_all
        engine.reset_all = lambda: (resets.append(1), reset())

    window = RecordingWindow()
    engine, session, lines = run_serial(demonstration, files, prepare=fail_on_third_tap, display=window)
    assert any("tap 3: ValueError: bad features" in line for line in lines)
    assert resets == [] and engine.counts["taps"] == len(TAP_SECONDS)  # no tap is lost
    assert len(session.results) == len(TAP_SECONDS) - 1 and session.results[-1][0].number == len(TAP_SECONDS)
    shown = [line for line in window.lines if "last error: tap 3: ValueError: bad features" in line]
    assert shown and "last error" not in window.lines[0]


def test_an_error_in_the_file_of_the_taps_does_not_empty_the_engine(demonstration, tmp_path, monkeypatch):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    resets = []

    def watch_resets(engine, session):
        reset = engine.reset_all
        engine.reset_all = lambda: (resets.append(1), reset())

    class FullDisk:
        """A writer that takes the header and then fails, as a full disk does."""

        def __init__(self, handle):
            self.rows = 0

        def writerow(self, row):
            self.rows += 1
            if self.rows > 1:
                raise OSError("no space left on device")

    monkeypatch.setattr(demonstration.csv, "writer", FullDisk)
    engine, _session, lines = run_serial(demonstration, files, prepare=watch_resets, csv_path=tmp_path / "taps.csv")
    assert any("OSError: no space left on device" in line for line in lines)
    assert resets == [] and engine.counts["taps"] == len(TAP_SECONDS)


def test_the_file_of_the_taps_gets_new_lines_after_a_restart_and_one_header(demonstration, tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    csv_path = tmp_path / "live" / "session.csv"
    for _ in range(2):
        run_serial(demonstration, files, csv_path=csv_path)
    rows = csv_path.read_text().splitlines()
    assert rows[0].startswith("time,tap,state") and sum(row.startswith("time,tap") for row in rows) == 1
    assert len(rows) == 1 + 2 * len(TAP_SECONDS)


class BrokenWindow:
    """A window that fails at every refresh."""

    open = True

    def __init__(self):
        self.refreshes = 0
        self.closed = False

    def show_prompt(self, *args):
        pass

    def show_text(self, *args):
        pass

    show_single = show_double = show_text

    def refresh(self, *args):
        self.refreshes += 1
        raise RuntimeError("the window is gone")

    def clear_result(self):
        pass

    def close(self):
        self.closed = True


def test_a_window_that_fails_is_switched_off_and_the_log_goes_on(demonstration, tmp_path):
    files, _ = simulated_take(tmp_path, TAP_SECONDS, TAP_CENTRES)
    window = BrokenWindow()
    engine, session, lines = run_serial(demonstration, files, display=window)
    assert window.refreshes == demonstration.DISPLAY_FAILURES
    assert sum("window: RuntimeError" in line for line in lines) == 1  # the same message is logged once
    assert any("the window is switched off" in line for line in lines)
    assert window.closed
    assert engine.counts["taps"] == len(TAP_SECONDS) and len(session.results) == len(TAP_SECONDS)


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
def adaptation(demonstration, tmp_path_factory):
    """A model of session 2 without pass 3, and statistics that start from 64 taps of pass 5 (8 in each zone)."""
    if not (RAW / SESSION).is_dir():
        pytest.skip("session 2 is not in the data directory")
    model = demonstration.train_model(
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
    classifier = demonstration.Classifier(model, warmup=8)
    taps = offline_taps({"raw": raw}, chosen)
    classifier.calibrate(
        [(int(zone[j]), classifier.vectors(tap)) for j, tap in zip(chosen, taps)], False, log=lambda text: None
    )
    return classifier


@needs_session
def test_the_replay_accuracy_is_near_the_offline_accuracy(replay, adaptation, demonstration):
    """The same classifier on the live taps and on the offline taps of the same part of the take.

    Both start from the same fixed statistics (64 calibration taps of pass 5), and the model has not seen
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
    session = demonstration.Session(live_classifier, log=lambda text: None)
    for tap in replay["taps"]:
        session.on_tap(tap)
    score = demonstration.score_against_labels(session.results, replay["rows"], replay["first"], replay["stop"])
    print(
        f"offline single {100 * offline_single:.1f} %, replay single {score['single_accuracy']:.1f} % "
        f"on {score['single_taps']} taps, replay double {score['double_accuracy']:.1f} %, "
        f"recall {score['recall']:.1f} %, extra {score['extra']}, latency median {score['latency_median_ms']:.0f} ms"
    )
    assert score["recall"] >= 95.0
    assert score["single_accuracy"] >= 100 * offline_single - 5.0
    # The statistics are fixed after the calibration. The takes visit the table row by row, which would bias
    # running statistics (see "Online update of the statistics" in RESULTS.md).
    assert score["single_accuracy"] > 75.0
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
