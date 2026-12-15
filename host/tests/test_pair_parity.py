"""Check the two-board firmware pipeline against the host on synthetic taps, without recordings."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from test_inference_parity import binary, synthetic_take  # noqa: F401 - `binary` is a fixture

from touchwood.features import prepare

HOST = Path(__file__).resolve().parents[1]
BOARDS = ["A", "B"]


def load_script(name):
    sys.path.insert(0, str(HOST / "scripts"))  # `pair_parity` imports `inference_parity`
    try:
        specification = importlib.util.spec_from_file_location(name, HOST / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
    finally:
        sys.path.remove(str(HOST / "scripts"))
    return module


@pytest.fixture(scope="module")
def parity():
    return load_script("pair_parity")


@pytest.fixture(scope="module")
def relay():
    return load_script("pair_relay")


def with_sync(take: dict, start_ms: float, start_ticks: int, start_frame: int) -> dict:
    """Add the sync frames and the arrival times of a board whose first block starts `start_ms` after the PC time 0.

    `start_frame` is the USB frame number at the PC time 0. It is the same for all the boards of a take:
    they receive the same SOF packets. Each board has its own timer start.
    """
    blocks = len(take["seq"])
    end_ms = start_ms + 16.0 * (np.arange(blocks) + 1)
    frame = np.floor(end_ms - 0.3)
    return {
        **take,
        "sync_seq": take["seq"],
        "sync_end_ticks": ((start_ticks + np.round(end_ms * 16000)).astype(np.uint64) % 2**32).astype(np.uint32),
        "sync_frame": ((start_frame + frame) % 2048).astype(np.uint16),
        "sync_sof_ticks": ((start_ticks + frame * 16000).astype(np.uint64) % 2**32).astype(np.uint32),
        "audio_host_time": 1000.0 + end_ms / 1000.0,
    }


@pytest.fixture(scope="module")
def tiny_fit(tmp_path_factory):
    """An untrained two-board model with its export and its test taps, as `train_single_board.py --boards AB` saves them."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("litert_torch")
    from touchwood import torch_export
    from touchwood.torch_cnn import TouchwoodCNN

    torch.set_num_threads(1)
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    taps = 16
    raw, statistics = {}, {"boards": BOARDS, "taps": taps, "board_statistics": {}}
    for board in BOARDS:
        level = rng.uniform(200.0, 9000.0, (taps, 1))
        raw[f"audio_{board}"] = (rng.normal(size=(taps, 800)) * level).round().astype(np.int16)
        imu = rng.normal(size=(taps, 100, 6)) * [700, 500, 1500, 60, 120, 11] + [-50, 150, -8300, 20, 30, 50]
        raw[f"imu_{board}"] = imu.round().astype(np.int16)
    inputs = prepare(raw, tuple(BOARDS), True)
    for board in BOARDS:
        samples = inputs[f"imu_{board}"][:, 0].astype(float).reshape(-1, 6)
        log_energy = inputs[f"loge_{board}"].astype(float)
        mean = [*samples.mean(axis=0).tolist(), float(log_energy.mean())]
        variance = [*samples.var(axis=0).tolist(), float(log_energy.var())]
        statistics["board_statistics"][board] = {"mean": mean, "variance": variance}
        scale = np.sqrt(variance)
        inputs[f"imu_{board}"] = ((inputs[f"imu_{board}"] - np.array(mean[:6])) / scale[:6]).astype(np.float32)
        inputs[f"loge_{board}"] = ((inputs[f"loge_{board}"] - mean[6]) / scale[6]).astype(np.float32)
    difference = rng.normal(0.2, 1.1, (taps, 1))
    difference[3] = np.nan  # a tap without a shared time
    statistics["time"] = {"mean": [float(np.nanmean(difference))], "variance": [float(np.nanvar(difference))]}
    time = (difference - statistics["time"]["mean"]) / np.sqrt(statistics["time"]["variance"])
    inputs["time"] = np.nan_to_num(time).astype(np.float32)

    model = TouchwoodCNN(tuple(BOARDS), "both", 8, width=0.25, n_time=1).eval()
    directory = tmp_path_factory.mktemp("tiny-pair")
    fit, export = directory / "fits" / "final", directory / "exports" / "final"
    fit.mkdir(parents=True)
    export.mkdir(parents=True)
    for name, content in torch_export.export_int8(model, inputs).items():
        (export / f"{name}.tflite").write_bytes(content)
    construction = {"boards": tuple(BOARDS), "sensors": "both", "n_classes": 8, "width": 0.25, "n_time": 1}
    torch.save({"construction": {**construction, "n_handcrafted": 0}, "weights": model.state_dict()}, fit / "fit.pt")
    np.savez(fit / "test.npz", **inputs)
    np.savez(fit / "windows.npz", **raw)
    (fit / "statistics.json").write_text(json.dumps(statistics))
    taps_file = {
        "boards": BOARDS,
        "time_difference": [[None if np.isnan(value) else float(value) for value in row] for row in difference],
    }
    (fit / "taps.json").write_text(json.dumps(taps_file))
    return fit, export


def test_message_block_has_the_layout_and_the_checksum_of_the_firmware(parity):
    # The check value of CRC-16/CCITT-FALSE.
    assert parity.crc16(b"123456789") == 0x29B1
    audio, imu = np.arange(-16, 16, dtype=np.int8), np.arange(100, 116, dtype=np.int8)
    block = parity.encode_message(1, audio, imu, 0.5)
    assert len(block) == 64
    assert block[:2] == bytes([1, 1])
    assert block[8:12] == np.float32(0.5).tobytes()
    assert block[14:46] == audio.tobytes() and block[46:62] == imu.tobytes()
    assert int.from_bytes(block[62:], "little") == parity.crc16(block[:62])
    with pytest.raises(ValueError, match="sizes"):
        parity.encode_message(0, audio[:8], imu, 0.0)


def test_pair_stream_keeps_the_arrival_order_and_puts_the_times_before_their_block(parity):
    rng = np.random.default_rng(0)
    takes = [
        with_sync(synthetic_take(rng, [], seconds=0.1), 0.0, 5, 100),
        with_sync(synthetic_take(rng, [], seconds=0.1), 4.0, 4_000_000_000, 100),
    ]
    stream = parity.pair_stream(takes)
    records, cursor = [], 0
    while cursor < len(stream):
        kind, board, host, _, count = parity.struct.unpack_from("<BBQIH", stream, cursor)
        cursor += 16 + {1: 2 * count, 2: 12 * count, 3: 10}[kind]
        records.append((kind, board, host))
    assert cursor == len(stream)
    assert [host for _, _, host in records] == sorted(host for _, _, host in records)
    for board in (0, 1):
        kinds = [kind for kind, owner, _ in records if owner == board and kind != 2]
        # Each microphone block follows its hardware times.
        assert kinds == [3, 1] * (len(kinds) // 2)
    # The microphone blocks of board 1 arrive 4 ms after those of board 0.
    first = {board: next(host for kind, owner, host in records if kind == 1 and owner == board) for board in (0, 1)}
    assert first[1] - first[0] == pytest.approx(4000, abs=50)


def test_relay_copies_only_the_message_lines_of_the_secondary_board(relay):
    class Port:
        def __init__(self):
            self.written = b""

        def write(self, data):
            self.written += data

        def flush(self):
            pass

    port, printed = Port(), []
    assert relay.handle_line("secondary", b"pair QUJD\r\n", port, printed.append)
    assert not relay.handle_line("secondary", b"status selftest=ok\r\n", port, printed.append)
    assert not relay.handle_line("main", b"pair QUJD\r\n", port, printed.append)
    assert not relay.handle_line("main", b"\r\n", port, printed.append)
    assert port.written == b"pair QUJD\n"
    assert printed == ["secondary: pair QUJD", "secondary: status selftest=ok", "main: pair QUJD"]


def test_firmware_head_inputs_and_probabilities_equal_the_host(parity, binary, tiny_fit, tmp_path):  # noqa: F811
    fit, export = tiny_fit
    report, reference = parity.window_parity(binary, fit, export, tmp_path / "work", tmp_path / "models")
    assert report["taps"] == 16
    assert reference.shape == (16, 8)
    assert report["head_inputs"] == 16 * 99
    assert report["head_int8_inputs_different"] == 0
    assert report["time_input_max_difference"] < 1e-6
    # The second fully connected layer of the head can differ by one step before the softmax.
    assert report["probability_max_difference"] <= 0.05
    assert (tmp_path / "models" / "self_test_secondary.bin").stat().st_size == 2800 + 64
    assert (tmp_path / "models" / "self_test_main.bin").stat().st_size == 2800 + 64 + 8 + 8


def test_firmware_code_matches_the_taps_of_two_replayed_boards(parity, binary, tiny_fit, tmp_path):  # noqa: F811
    fit, export = tiny_fit
    # The wave reaches board B 2 ms (32 samples) after board A. Board B starts 4 ms after board A, so the
    # same instant is 64 samples earlier in its stream. The second take has one tap that only A hears.
    onsets_a = [24000, 32000, 60000]
    onsets_b = [onset + 32 - 64 for onset in onsets_a]
    session = tmp_path / "data" / "s1"
    session.mkdir(parents=True)
    rng = np.random.default_rng(3)
    np.savez(session / "A_p05_06_1.npz", **with_sync(synthetic_take(rng, onsets_a), 0.0, 5, 100))
    np.savez(session / "B_p05_06_1.npz", **with_sync(synthetic_take(rng, onsets_b), 4.0, 4_000_000_000, 100))
    np.savez(session / "A_noise_objects_2.npz", **with_sync(synthetic_take(rng, [40000]), 0.0, 9, 2000))
    np.savez(session / "B_noise_objects_2.npz", **with_sync(synthetic_take(rng, []), 4.0, 77, 2000))
    takes = parity.PairTakes(tmp_path / "data", "s1", BOARDS, tmp_path / "streams")
    (tmp_path / "work").mkdir()
    statistics = parity.statistics_file(json.loads((fit / "statistics.json").read_text()), tmp_path / "work" / "s.txt")
    events = takes.replay(binary, export, statistics)
    taps = {
        "boards": BOARDS,
        "take_label": ["p05_06"] * 3,
        "take_stamp": ["1"] * 3,
        "onsets": {"A": onsets_a, "B": onsets_b},
        "time_difference": [[2.0]] * 3,
        "zone": [5] * 3,
        "outside_band": [True] * 3,
        "tap_pair": [0, 0, -1],
    }
    report = parity.stream_parity(takes, events, taps, np.full((3, 8), 0.125))
    assert report["matched_taps"] == 3
    assert report["taps_of_the_main_board_alone"] == 0
    assert report["taps_of_the_secondary_board_alone"] == 0
    assert report["matched_taps_without_label"] == 0
    assert report["matched_taps_in_noise_takes"] == 0
    assert report["single_board_taps_in_noise_takes"] == 1
    # The picked onsets are within a few samples of 62.5 us of the true ones on each board.
    assert report["time_difference_error_us"]["maximum_absolute"] < 300
    assert report["ticks_per_frame"]["minimum"] == pytest.approx(16000.0, abs=0.01)
    assert report["online_double_taps"] == 1
    assert report["firmware"]["n_pairs"] == 1
