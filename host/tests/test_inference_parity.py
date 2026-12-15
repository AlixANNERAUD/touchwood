"""Check the firmware pipeline against the host pipeline on synthetic taps, without recordings."""

import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from touchwood.features import prepare

HOST = Path(__file__).resolve().parents[1]
BOARD = "B"


def load_script(name):
    specification = importlib.util.spec_from_file_location(name, HOST / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def parity():
    return load_script("inference_parity")


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    if shutil.which("cargo") is None:
        pytest.skip("cargo is not installed")
    target = Path(os.environ.get("CARGO_TARGET_DIR") or tmp_path_factory.mktemp("cargo-target"))
    subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(HOST / "inference-check" / "Cargo.toml")],
        check=True,
        env={**os.environ, "CARGO_TARGET_DIR": str(target)},
    )
    return target / "release" / "inference-check"


def synthetic_take(rng, onsets, seconds=6.0):
    """One take in the format of `scripts/record.py`: noise, one decaying burst at each onset, IMU at 1 kHz."""
    samples = int(seconds * 16000) // 256 * 256
    audio = rng.normal(0.0, 4.0, samples)
    age = np.arange(480)
    for onset in onsets:
        audio[onset : onset + 480] += 9000.0 * np.sin(0.9 * age) * np.exp(-age / 120.0)
    blocks = samples // 256
    frames = int(seconds * 100) - 1
    imu = rng.normal(0.0, 30.0, (frames * 10, 6)).round() + np.array([-50, 150, -8300, 20, 30, 50])
    for onset in onsets:
        index = onset // 16
        imu[index : index + 40, :3] += 600.0 * np.exp(-np.arange(40) / 12.0)[:, None]
    return {
        "audio": audio.round().astype(np.int16),
        "seq": np.arange(blocks, dtype=np.uint32),
        # The clock wraps in the take: the firmware code and the script must both continue it.
        "audio_timestamp": ((np.arange(blocks) + 1) * 16000 + 2**32 - 3_000_000).astype(np.uint64).astype(np.uint32),
        "imu": imu.astype(np.int16),
        "imu_frame_seq": (np.arange(frames) * 10).astype(np.uint32),
        "imu_frame_len": np.full(frames, 10, dtype=np.uint32),
        "imu_frame_timestamp": ((np.arange(frames) + 1) * 10000 + 2**32 - 3_000_000)
        .astype(np.uint64)
        .astype(np.uint32),
    }


@pytest.fixture(scope="module")
def tiny_fit(tmp_path_factory):
    """An untrained single-board model with its export and its test taps, as `train_single_board.py` saves them."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("litert_torch")
    from touchwood import torch_export
    from touchwood.torch_cnn import TouchwoodCNN

    torch.set_num_threads(1)
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    taps = 24
    level = rng.uniform(200.0, 9000.0, (taps, 1))
    audio = (rng.normal(size=(taps, 800)) * level + rng.uniform(-300, 300, (taps, 1))).round().astype(np.int16)
    imu = (rng.normal(size=(taps, 100, 6)) * [700, 500, 1500, 60, 120, 11] + [-50, 150, -8300, 20, 30, 50]).round()
    imu = imu.astype(np.int16)
    inputs = prepare({f"audio_{BOARD}": audio, f"imu_{BOARD}": imu}, (BOARD,), True)
    samples = inputs[f"imu_{BOARD}"][:, 0].astype(float).reshape(-1, 6)
    log_energy = inputs[f"loge_{BOARD}"].astype(float)
    mean = [*samples.mean(axis=0).tolist(), float(log_energy.mean())]
    variance = [*samples.var(axis=0).tolist(), float(log_energy.var())]
    scale = np.sqrt(variance)
    inputs[f"imu_{BOARD}"] = ((inputs[f"imu_{BOARD}"] - np.array(mean[:6])) / scale[:6]).astype(np.float32)
    inputs[f"loge_{BOARD}"] = ((inputs[f"loge_{BOARD}"] - mean[6]) / scale[6]).astype(np.float32)

    model = TouchwoodCNN((BOARD,), "both", 8, width=0.25).eval()
    directory = tmp_path_factory.mktemp("tiny")
    fit, export = directory / "fits" / "final", directory / "exports" / "final"
    fit.mkdir(parents=True)
    export.mkdir(parents=True)
    for name, content in torch_export.export_int8(model, inputs).items():
        (export / f"{name}.tflite").write_bytes(content)
    construction = {"boards": (BOARD,), "sensors": "both", "n_classes": 8, "width": 0.25, "n_time": 0}
    torch.save({"construction": {**construction, "n_handcrafted": 0}, "weights": model.state_dict()}, fit / "fit.pt")
    np.savez(fit / "test.npz", **inputs)
    np.savez(fit / "windows.npz", audio=audio, imu=imu)
    (fit / "statistics.json").write_text(json.dumps({"mean": mean, "variance": variance}))
    return fit, export


def test_zone_and_band_follow_the_sweep(parity):
    sweep = pytest.importorskip("touchwood.sweep")
    for column in range(16):
        for row in range(8):
            label = f"p{column:02d}_{row:02d}"
            assert parity.zone_of_point(label) == sweep.zone_of_label(label, (16, 8), (4, 2))
            assert parity.outside_band(label) == (sweep.border_distance_cm(label, (4, 2)) > parity.BAND_CM)


def test_stream_records_are_in_time_order_with_the_imu_first(parity):
    take = synthetic_take(np.random.default_rng(0), [], seconds=0.1)
    stream = parity.take_stream(take)
    kinds, cursor = [], 0
    while cursor < len(stream):
        kind, timestamp, count = parity.struct.unpack_from("<BIH", stream, cursor)
        kinds.append((kind, timestamp, count))
        cursor += 7 + 2 * count * (1 if kind == 1 else 6)
    assert cursor == len(stream)
    # 0.1 s: the IMU frames end at 10 ms, 20 ms, ..., the microphone blocks at 16 ms, 32 ms, ...
    assert [kind for kind, _, _ in kinds[:5]] == [2, 1, 2, 2, 1]
    assert {count for kind, _, count in kinds if kind == 1} == {256}
    assert {count for kind, _, count in kinds if kind == 2} == {10}
    with pytest.raises(ValueError, match="gaps"):
        parity.take_stream({**take, "seq": take["seq"] * 2})


def test_labels_file_gives_zones_and_pairs(parity, tmp_path):
    session = tmp_path / "s1"
    session.mkdir()
    np.savez(session / "B_sequence_1.npz", audio=np.zeros(4, dtype=np.int16))
    (session / "sequence_labels.csv").write_text(
        "label,onset_B\np00_00,100.5\np00_00,5000\np15_07,9000\np04_03,20000\np04_03,24000\np04_03,28000\n"
    )
    labels = parity.csv_labels(tmp_path, "s1", "B")
    take = ("sequence", "1")
    assert labels["onset"] == [100.5, 5000.0, 9000.0, 20000.0, 24000.0, 28000.0]
    assert labels["zone"] == [0, 0, 7, 1, 1, 1]
    # A run of exactly two rows of one point is a pair. A run of three rows is not.
    assert labels["pair"] == [(take, 0), (take, 0), None, None, None, None]
    assert labels["outside_band"] == [True, True, True, False, False, False]


def test_accuracies_fuse_the_two_taps_of_a_pair(parity):
    scores = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.45, 0.55]])
    zone = np.array([0, 0, 1, 0])
    result = parity.accuracies(scores, zone, ["a", "a", None, "b"], np.array([True, True, False, False]))
    assert result["single"] == 0.5
    assert (result["double"], result["n_pairs"]) == (1.0, 1)
    assert (result["band_single"], result["band_double"], result["band_n_test"]) == (0.5, 1.0, 2)


def test_self_test_files_hold_a_tap_and_its_int8_head_output(parity, tmp_path):
    rng = np.random.default_rng(5)
    audio = rng.integers(-3000, 3000, (2, 800)).astype(np.int16)
    imu = rng.integers(-9000, 9000, (2, 100, 6)).astype(np.int16)
    np.savez(tmp_path / "windows.npz", audio=audio, imu=imu)
    scores = np.array([[0.0, 3 / 256, 250 / 256, 3 / 256, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    parity.write_self_test(tmp_path, scores, tmp_path / "models")
    record = np.fromfile(tmp_path / "models" / "self_test_windows.bin", dtype="<i2")
    assert record.tolist() == [*audio[0].tolist(), *imu[0].ravel().tolist()]
    expected = np.fromfile(tmp_path / "models" / "self_test_expected.bin", dtype=np.int8)
    assert expected.tolist() == [-128, -125, 122, -125, -128, -128, -128, -128]
    with pytest.raises(ValueError, match="scale"):
        parity.write_self_test(tmp_path, scores + 0.001, tmp_path / "models")


def test_self_test_keeps_a_tap_where_the_firmware_equals_litert(parity, tmp_path):
    rng = np.random.default_rng(6)
    audio = rng.integers(-3000, 3000, (3, 800)).astype(np.int16)
    imu = rng.integers(-9000, 9000, (3, 100, 6)).astype(np.int16)
    np.savez(tmp_path / "windows.npz", audio=audio, imu=imu)
    scores = np.zeros((3, 8), dtype=np.float32)
    scores[0, :4] = [64 / 256, 64 / 256, 64 / 256, 64 / 256]
    scores[1, :2] = [128 / 256, 128 / 256]
    scores[2, :3] = [100 / 256, 100 / 256, 56 / 256]
    # Tap 0 has the most outputs above the zero point, but the firmware differs from LiteRT on it.
    parity.write_self_test(tmp_path, scores, tmp_path / "models", usable=np.array([False, True, True]))
    record = np.fromfile(tmp_path / "models" / "self_test_windows.bin", dtype="<i2")
    assert record.tolist() == [*audio[2].tolist(), *imu[2].ravel().tolist()]
    with pytest.raises(ValueError, match="no tap"):
        parity.write_self_test(tmp_path, scores, tmp_path / "models", usable=np.zeros(3, dtype=bool))


def test_firmware_inputs_and_probabilities_equal_the_host_on_the_same_windows(parity, binary, tiny_fit, tmp_path):
    fit, export = tiny_fit
    report, reference, same = parity.window_parity(binary, fit, export, tmp_path)
    assert same.shape == (24,)
    assert report["taps"] == 24
    assert reference.shape == (24, 8)
    assert report["audio_int8_inputs_different"] == 0
    assert report["imu_int8_inputs_different"] == 0
    assert report["audio_input_max_difference"] < 1e-6
    assert report["imu_input_max_difference"] < 1e-5
    assert report["log_energy_max_difference"] < 1e-5
    # The second fully connected layer of the head can differ by one step before the softmax.
    assert report["probability_max_difference"] <= 0.05


def test_firmware_code_finds_the_taps_of_a_replayed_take(parity, binary, tiny_fit, tmp_path):
    fit, export = tiny_fit
    onsets = [24000, 32000, 60000]
    session = tmp_path / "data" / "s1"
    session.mkdir(parents=True)
    np.savez(session / "B_p05_06_1.npz", **synthetic_take(np.random.default_rng(3), onsets))
    np.savez(session / "B_noise_silence_2.npz", **synthetic_take(np.random.default_rng(4), []))
    takes = parity.Takes(tmp_path / "data", "s1", BOARD, tmp_path / "streams")
    take = ("p05_06", "1")
    labels = {
        "take": [take] * 3,
        "onset": onsets,
        "zone": [parity.zone_of_point("p05_06")] * 3,
        "pair": [(take, 0), (take, 0), None],
        "outside_band": [True] * 3,
    }
    statistics = parity.statistics_options(json.loads((fit / "statistics.json").read_text()))
    events = takes.replay(binary, export, statistics)
    report = parity.stream_parity(takes, events, labels, None)
    assert report["matched_taps"] == 3
    assert report["detections_without_label"] == 0
    assert report["detections_in_noise_takes"] == 0
    assert report["dropped_taps"] == 0
    assert report["onset_not_picked"] == 0
    assert report["onset_difference_samples"]["maximum_absolute"] < 4
    # The IMU runs at 1 kHz with exact timestamps: the firmware code and the host fits agree.
    assert set(report["imu_start_difference_samples"]) <= {"-1", "0", "1"}
    assert report["imu_rate_hz"]["minimum"] == pytest.approx(1000.0, abs=1.0)
    # The second tap is 0.5 s after the first tap: the firmware fuses them. The third tap is alone.
    assert report["online_double_taps"] == 1
    assert report["firmware"]["n_pairs"] == 1
