"""Compare the tap pipeline of `firmware/inference` with the host pipeline on recorded taps.

Run from `host/` in the export environment, after `scripts/train_single_board.py` and
`scripts/export_torch_cnn.py`:

```sh
PYTHONPATH=src uv run --project firmware-export --group export python scripts/inference_parity.py \\
    --fits "$fits" --exports "$exports" --data data/raw --work "$work"
```

`--fits` holds one folder for each fit of `train_single_board.py` (`final`, `fold0`, ...). `--exports`
holds a folder with the same name for each fit, with the three `.tflite` parts. The script runs
`host/inference-check`, which compiles the pipeline source of the firmware for the PC. It builds this
binary with cargo when `--binary` is not given.

For each fit, the script makes two comparisons on the test taps of the fit:

1. Windows. The firmware code gets the raw windows of the host loader. The script compares its model
   inputs with the inputs of the training, and its zone probabilities with the int8 model on the builtin
   kernels of LiteRT. This checks the input computation, the quantisation and the runtime.
2. Streams. The firmware code gets each take as the board receives it: the microphone blocks and the IMU
   frames with their board timestamps, in time order. It detects the taps, cuts its own windows and
   classifies them. The script matches its taps to the taps of the host loader within 30 ms. This also
   checks the detector, the onset and the alignment of the IMU window. The replay runs two times: with
   the statistics of the training taps, and with the running statistics of the firmware.

The accuracy of the `final` fit is not a result: its test taps are its training taps. The accuracy of the
`fold<k>` fits is a result: each tap is scored by the fit that did not train on it.

`--cross-session NAME` also replays the labelled takes of another session with the `final` fit, which
did not train on that session.

`--firmware-self-test DIRECTORY` writes the stored tap of the self-test of the firmware from the
`final` fit: `self_test_windows.bin` (the raw windows of its first test tap, in the record format of
`inference-check windows`) and `self_test_expected.bin` (the 8 int8 outputs of the head for this tap on
the builtin kernels of LiteRT). Give `firmware/inference/models`. `--skip-streams` leaves out the replay.
`--only NAME` uses one fit of `--fits`.

The report goes to `--work/report.json`, and a summary to stdout.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np

HOST = Path(__file__).resolve().parents[1]
CHECK = HOST / "inference-check"
BLOCK = 256
AUDIO_LEN, IMU_LEN, IMU_AXES, HEAD_INPUTS, ZONES = 800, 100, 6, 49, 8
PRE, IMU_PRE = 80, 4
MATCH_SAMPLES = 480  # 30 ms
ZONE_GRID, POINT_GRID = (4, 2), (16, 8)
BAND_CM = 10.0


def resolve_binary(path: Path | None) -> Path:
    """Return the inference-check binary, building it with cargo when no path is given."""
    if path is not None:
        if not path.exists():
            raise FileNotFoundError(f"no inference-check binary at {path}")
        return path
    if shutil.which("cargo") is None:
        raise RuntimeError("cargo is not on PATH: build host/inference-check or pass --binary")
    subprocess.run(["cargo", "build", "--release", "--manifest-path", str(CHECK / "Cargo.toml")], check=True)
    target = os.environ.get("CARGO_TARGET_DIR")
    return (Path(target) if target else CHECK / "target") / "release" / "inference-check"


def zone_of_point(label: str) -> int:
    """Zone of a tap point `p<column>_<row>`, as `touchwood.sweep.zone_of_label`."""
    column, row = (int(part) for part in label[1:].split("_"))
    return (row // (POINT_GRID[1] // ZONE_GRID[1])) * ZONE_GRID[0] + column // (POINT_GRID[0] // ZONE_GRID[0])


def outside_band(label: str) -> bool:
    """True if the tap point is more than `BAND_CM` from each internal border of the zone grid."""
    column, row = (int(part) for part in label[1:].split("_"))
    x, y = 10.0 * (column + 0.5), 10.0 * (row + 0.5)
    return min(abs(x - 40.0), abs(x - 80.0), abs(x - 120.0), abs(y - 40.0)) > BAND_CM


def write_self_test(fit: Path, reference_scores: np.ndarray, directory: Path, usable: np.ndarray | None = None) -> None:
    """Write one tap of a fit and the int8 head output of LiteRT for it, for the firmware self-test.

    `usable` marks the taps whose firmware output on the PC equals the LiteRT output. Among them, the tap
    with the most outputs above the zero point is stored: it makes the comparison more sensitive. A tap
    where the firmware and LiteRT differ by one step would make the self-test fail.
    """
    # The head ends in a softmax: its int8 output has the scale 1/256 and the zero point -128.
    expected_all = np.rint(reference_scores.astype(np.float64) * 256.0) - 128.0
    if not np.allclose((expected_all + 128.0) / 256.0, reference_scores, atol=1e-6):
        raise ValueError("the head output does not have the scale 1/256 and the zero point -128")
    usable = np.ones(len(reference_scores), dtype=bool) if usable is None else np.asarray(usable, dtype=bool)
    if not usable.any():
        raise ValueError("no tap has the same firmware and LiteRT output")
    active = np.where(usable, (expected_all > -128).sum(axis=1), -1)
    tap = int(np.argmax(active))
    expected = expected_all[tap]
    with np.load(fit / "windows.npz") as windows:
        record = np.concatenate([windows["audio"][tap].ravel(), windows["imu"][tap].ravel()]).astype("<i2")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "self_test_windows.bin").write_bytes(record.tobytes())
    (directory / "self_test_expected.bin").write_bytes(expected.astype(np.int8).tobytes())


def statistics_options(statistics: dict) -> list[str]:
    def text(values) -> str:
        return ",".join(repr(float(value)) for value in values)

    return ["--mean", text(statistics["mean"]), "--variance", text(statistics["variance"])]


# --------------------------------------------------------------------------- windows


def window_parity(binary: Path, fit: Path, export: Path, work: Path) -> tuple[dict, np.ndarray]:
    """Compare the firmware code with the host on the raw windows of the test taps of one fit.

    Returns the report and the int8 zone probabilities of LiteRT, the reference of the stream comparison.
    """
    import torch

    from touchwood.export import TFLiteModel
    from touchwood.torch_cnn import TouchwoodCNN
    from touchwood.torch_export import builtin_interpreter, predict_int8

    statistics = json.loads((fit / "statistics.json").read_text())
    with np.load(fit / "windows.npz") as windows:
        audio, imu = windows["audio"], windows["imu"]
    taps = len(audio)
    work.mkdir(parents=True, exist_ok=True)
    records = np.concatenate([audio.reshape(taps, -1), imu.reshape(taps, -1)], axis=1).astype("<i2")
    (work / "windows.bin").write_bytes(records.tobytes())
    subprocess.run(
        [str(binary), "windows", str(export), str(work / "windows.bin"), str(work / "windows-output.bin")]
        + statistics_options(statistics),
        check=True,
        capture_output=True,
    )
    output = np.fromfile(work / "windows-output.bin", dtype="<f4").reshape(taps, -1)
    firmware_audio, firmware_imu, firmware_head, firmware_scores = np.split(
        output, np.cumsum([AUDIO_LEN, IMU_LEN * IMU_AXES, HEAD_INPUTS]), axis=1
    )

    saved = torch.load(fit / "fit.pt", weights_only=True, map_location="cpu")
    model = TouchwoodCNN(**saved["construction"]).eval()
    model.load_state_dict(saved["weights"])
    (board,) = model.boards
    with np.load(fit / "test.npz") as test:
        inputs = dict(test)
    parts = {path.stem: path.read_bytes() for path in sorted(export.glob("*.tflite"))}
    reference_scores = predict_int8(model, parts, inputs)
    host_audio = inputs[f"audio_{board}"].reshape(taps, -1)
    host_imu = inputs[f"imu_{board}"].reshape(taps, -1)
    host_log_energy = inputs[f"loge_{board}"].reshape(taps)
    encoders = {name: TFLiteModel(parts[name], interpreter_factory=builtin_interpreter) for name in parts}
    int8_audio = encoders["audio_encoder"].quantize(host_audio) != encoders["audio_encoder"].quantize(firmware_audio)
    int8_imu = encoders["imu_encoder"].quantize(host_imu) != encoders["imu_encoder"].quantize(firmware_imu)
    same_scores = (firmware_scores == reference_scores).all(axis=1)
    report = {
        "taps": taps,
        "audio_input_max_difference": float(np.abs(host_audio - firmware_audio).max()),
        "imu_input_max_difference": float(np.abs(host_imu - firmware_imu).max()),
        "log_energy_max_difference": float(np.abs(host_log_energy - firmware_head[:, 32]).max()),
        "audio_int8_inputs_different": int(int8_audio.sum()),
        "audio_int8_inputs": int(int8_audio.size),
        "imu_int8_inputs_different": int(int8_imu.sum()),
        "imu_int8_inputs": int(int8_imu.size),
        "taps_with_equal_probabilities": int(same_scores.sum()),
        "probability_max_difference": float(np.abs(firmware_scores - reference_scores).max()),
        "taps_with_equal_zone": int((firmware_scores.argmax(axis=1) == reference_scores.argmax(axis=1)).sum()),
    }
    return report, reference_scores, same_scores


# --------------------------------------------------------------------------- streams


def take_stream(take: dict) -> bytes:
    """The records of one take for `inference-check stream`: microphone blocks and IMU frames in time order."""
    sequence = take["seq"].astype(np.int64)
    if np.any(np.diff(sequence) != 1):
        raise ValueError("the take has gaps in the microphone blocks")
    audio = take["audio"].astype("<i2")
    imu = take["imu"].astype("<i2")
    audio_time = np.unwrap(take["audio_timestamp"].astype(np.float64), period=2.0**32)
    lengths = take["imu_frame_len"].astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    imu_time = np.unwrap(take["imu_frame_timestamp"].astype(np.float64), period=2.0**32)
    # The two streams share the board clock. Their first timestamps are less than half a period apart.
    imu_time += 2.0**32 * np.round((audio_time[0] - imu_time[0]) / 2.0**32)
    records = [(time, 1, block) for block, time in enumerate(audio_time)]
    records += [(time, 0, frame) for frame, time in enumerate(imu_time)]
    records.sort()  # an IMU frame comes first at equal times: the firmware reads the IMU channel first
    out = bytearray()
    for _, kind, index in records:
        if kind == 1:
            samples = audio[index * BLOCK : (index + 1) * BLOCK]
            out += struct.pack("<BIH", 1, int(take["audio_timestamp"][index]), len(samples)) + samples.tobytes()
        else:
            samples = imu[starts[index] : starts[index] + lengths[index]]
            out += struct.pack("<BIH", 2, int(take["imu_frame_timestamp"][index]), len(samples)) + samples.tobytes()
    return bytes(out)


def host_imu_start(take: dict, onsets: np.ndarray) -> np.ndarray:
    """First IMU sample of the window of each onset, with the fits of `touchwood.dataset.load_recordings`."""
    blocks = len(take["seq"])
    audio_time = np.unwrap(take["audio_timestamp"].astype(np.float64), period=2.0**32)
    audio_fit = np.polyfit((np.arange(blocks) + 1.0) * BLOCK, audio_time, 1)
    frame_sequence = take["imu_frame_seq"].astype(np.int64)
    frame_index = frame_sequence - frame_sequence[0] + take["imu_frame_len"].astype(np.int64) - 1
    imu_time = np.unwrap(take["imu_frame_timestamp"].astype(np.float64), period=2.0**32)
    imu_time += 2.0**32 * np.round((audio_time[0] - imu_time[0]) / 2.0**32)
    imu_fit = np.polyfit(frame_index.astype(float), imu_time, 1)
    return np.round((np.polyval(audio_fit, onsets) - imu_fit[1]) / imu_fit[0]).astype(int) - IMU_PRE


def match_one_to_one(detections: np.ndarray, references: np.ndarray, tolerance: float) -> np.ndarray:
    """For each detection, the index of its reference, or -1 (as `touchwood.gating.match_one_to_one`)."""
    match = np.full(len(detections), -1)
    if not len(detections) or not len(references):
        return match
    distance = np.abs(np.asarray(detections, float)[:, None] - np.asarray(references, float)[None, :])
    rows, columns = np.nonzero(distance <= tolerance)
    used = np.zeros(len(references), dtype=bool)
    for pair in np.argsort(distance[rows, columns], kind="stable"):
        row, column = rows[pair], columns[pair]
        if match[row] < 0 and not used[column]:
            match[row] = column
            used[column] = True
    return match


class Takes:
    """The takes of one board in one session, as stream files in recording order."""

    def __init__(self, data: Path, session: str, board: str, work: Path):
        self.files = {}
        self.noise = set()
        self.streams = {}
        work.mkdir(parents=True, exist_ok=True)
        paths = sorted((data / session).glob(f"{board}_*.npz"), key=lambda path: path.stem.split("_")[-1])
        for path in paths:
            _, *label, stamp = path.stem.split("_")
            key = ("_".join(label), stamp)
            stream = work / f"{path.stem}.stream"
            if not stream.exists():
                with np.load(path) as take:
                    try:
                        stream.write_bytes(take_stream(take))
                    except (ValueError, KeyError) as error:
                        print(f"skip {path.name}: {error}")
                        continue
            self.files[key] = path
            self.streams[key] = stream
            if key[0].startswith("noise"):
                self.noise.add(key)
        self.keys = list(self.streams)

    def replay(self, binary: Path, export: Path, options: list[str]) -> dict:
        """Taps of the firmware code for each take: onset, IMU start, probabilities and decision."""
        command = [str(binary), "stream", str(export), *(str(self.streams[key]) for key in self.keys), *options]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        events = {key: {"taps": [], "dropped": 0} for key in self.keys}
        for line in result.stdout.splitlines():
            event = json.loads(line)
            take = events[self.keys[event["take"]]]
            if event["event"] == "tap":
                take["taps"].append(event)
            elif event["event"] == "dropped":
                take["dropped"] += 1
            else:
                take["end"] = event
        return events


def accuracies(scores: np.ndarray, zone: np.ndarray, pair: list, outside: np.ndarray) -> dict:
    """Single-tap and double-tap accuracy, for all taps and outside the dead band.

    `pair` gives a key for the pair of each tap, or None. A pair counts if both of its taps have scores.
    """
    members: dict = {}
    for row, key in enumerate(pair):
        if key is not None:
            members.setdefault(key, []).append(row)
    pairs = np.asarray([rows for rows in members.values() if len(rows) == 2], dtype=int).reshape(-1, 2)

    def accuracy(keep: np.ndarray, prefix: str) -> dict:
        kept_pairs = pairs[keep[pairs].all(axis=1)] if len(pairs) else pairs
        double = None
        if len(kept_pairs):
            double = float((scores[kept_pairs].mean(axis=1).argmax(axis=1) == zone[kept_pairs[:, 0]]).mean())
        return {
            f"{prefix}single": float((scores[keep].argmax(axis=1) == zone[keep]).mean()) if keep.any() else None,
            f"{prefix}double": double,
            f"{prefix}n_test": int(keep.sum()),
            f"{prefix}n_pairs": len(kept_pairs),
        }

    return {**accuracy(np.ones(len(zone), dtype=bool), ""), **accuracy(np.asarray(outside, dtype=bool), "band_")}


def stream_parity(takes: Takes, events: dict, labelled: dict, reference_scores: np.ndarray | None) -> dict:
    """Match the taps of the firmware code to the labelled taps and compare them.

    `labelled` has one entry per labelled tap: `take` (label, stamp), `onset`, `zone`, `pair` and
    `outside_band`. `reference_scores` are the host int8 probabilities of the labelled taps, if any.
    """
    take_of = np.asarray([f"{label}_{stamp}" for label, stamp in labelled["take"]])
    onset = np.asarray(labelled["onset"], dtype=float)
    zone = np.asarray(labelled["zone"])
    firmware_scores = np.full((len(onset), ZONES), np.nan)
    onset_difference = np.full(len(onset), np.nan)
    imu_difference = np.full(len(onset), np.nan)
    online_double = np.zeros(len(onset), dtype=bool)
    online_zone = np.full(len(onset), -1)
    picked = np.zeros(len(onset), dtype=bool)
    extra, noise_detections, dropped, labelled_take_taps = 0, 0, 0, 0
    floors, rates = [], []
    for key in takes.keys:
        taps = events[key]["taps"]
        dropped += events[key]["dropped"]
        floors.append(events[key]["end"]["floor_db"])
        rates.append(events[key]["end"]["imu_rate"])
        if key in takes.noise:
            noise_detections += len(taps)
            continue
        rows = np.flatnonzero(take_of == f"{key[0]}_{key[1]}")
        if not len(rows):
            continue
        labelled_take_taps += len(taps)
        detected = np.asarray([tap["onset"] for tap in taps], dtype=float)
        match = match_one_to_one(detected, onset[rows], MATCH_SAMPLES)
        extra += int((match < 0).sum())
        with np.load(takes.files[key]) as take:
            host_start = host_imu_start(take, onset[rows])
        for tap, reference in zip(taps, match):
            if reference < 0:
                continue
            row = rows[reference]
            firmware_scores[row] = tap["probabilities"]
            onset_difference[row] = tap["onset"] - onset[row]
            imu_difference[row] = tap["imu_start"] - host_start[reference]
            online_double[row] = tap["double"]
            online_zone[row] = tap["zone"]
            picked[row] = tap["picked"]
    found = np.isfinite(firmware_scores[:, 0])
    window_shift = np.rint(onset[found] + onset_difference[found]) - np.rint(onset[found])
    report = {
        "labelled_taps": len(onset),
        "matched_taps": int(found.sum()),
        "missed_taps": int((~found).sum()),
        "detections_in_labelled_takes": labelled_take_taps,
        "detections_without_label": extra,
        "detections_in_noise_takes": noise_detections,
        "dropped_taps": dropped,
        "onset_not_picked": int((found & ~picked).sum()),
        "onset_difference_samples": {
            "median": float(np.median(onset_difference[found])),
            "median_absolute": float(np.median(np.abs(onset_difference[found]))),
            "percentile_95_absolute": float(np.percentile(np.abs(onset_difference[found]), 95)),
            "maximum_absolute": float(np.abs(onset_difference[found]).max()),
        },
        "same_microphone_window": int((window_shift == 0).sum()),
        "microphone_window_within_1_sample": int((np.abs(window_shift) <= 1).sum()),
        "imu_start_difference_samples": {
            str(int(value)): int(count)
            for value, count in zip(*np.unique(np.clip(imu_difference[found], -4, 4), return_counts=True))
        },
        "noise_floor_db": {"minimum": float(min(floors)), "maximum": float(max(floors))},
        "imu_rate_hz": {"minimum": float(min(rates)), "maximum": float(max(rates))},
        "firmware": accuracies(
            firmware_scores[found],
            zone[found],
            [pair for pair, kept in zip(labelled["pair"], found) if kept],
            np.asarray(labelled["outside_band"])[found],
        ),
    }
    second = found & online_double
    report["online_double_taps"] = int(second.sum())
    report["online_double_accuracy"] = float((online_zone[second] == zone[second]).mean()) if second.any() else None
    if reference_scores is not None:
        report["host_int8_same_taps"] = accuracies(
            reference_scores[found],
            zone[found],
            [pair for pair, kept in zip(labelled["pair"], found) if kept],
            np.asarray(labelled["outside_band"])[found],
        )
        report["host_int8_all_taps"] = accuracies(
            reference_scores, zone, labelled["pair"], np.asarray(labelled["outside_band"])
        )
        same = firmware_scores[found].argmax(axis=1) == reference_scores[found].argmax(axis=1)
        report["same_zone_as_host_int8"] = int(same.sum())
        exact = (window_shift == 0) & (imu_difference[found] == 0)
        report["taps_with_the_host_windows"] = int(exact.sum())
        report["same_zone_with_the_host_windows"] = int((same & exact).sum())
    return report


def fit_labels(fit: Path) -> dict:
    """The test taps of a fit in the form that `stream_parity` reads."""
    taps = json.loads((fit / "taps.json").read_text())
    takes = list(zip(taps["take_label"], taps["take_stamp"]))
    return {
        "session": taps["session"],
        "board": taps["board"],
        "take": takes,
        "onset": taps["onset"],
        "zone": taps["zone"],
        "pair": [(take, pair) if pair >= 0 else None for take, pair in zip(takes, taps["tap_pair"])],
        "outside_band": taps["outside_band"],
    }


def csv_labels(data: Path, session: str, board: str) -> dict:
    """The labelled taps of the continuous takes of a session, from their labels files."""
    labels: dict = {"take": [], "onset": [], "zone": [], "pair": [], "outside_band": []}
    for path in sorted((data / session).glob(f"{board}_*.npz")):
        _, *label, stamp = path.stem.split("_")
        label = "_".join(label)
        file = path.parent / f"{label}_{stamp}_labels.csv"
        if not file.exists():
            file = path.parent / f"{label}_labels.csv"
        if not file.exists():
            continue
        with file.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        points = [row["label"] for row in rows]
        for index, row in enumerate(rows):
            # A pair is a run of exactly two rows of one point, as in the loader.
            first = index
            while first > 0 and points[first - 1] == points[index]:
                first -= 1
            last = index
            while last + 1 < len(points) and points[last + 1] == points[index]:
                last += 1
            labels["take"].append((label, stamp))
            labels["onset"].append(float(row[f"onset_{board}"]))
            labels["zone"].append(zone_of_point(row["label"]))
            labels["pair"].append(((label, stamp), first) if last - first == 1 else None)
            labels["outside_band"].append(outside_band(row["label"]))
    return labels


def percent(value: float | None) -> str:
    return "none" if value is None else f"{100 * value:.1f} %"


def accuracy_line(name: str, result: dict) -> str:
    return (
        f"    {name}: single {percent(result['single'])} ({result['n_test']} taps), double "
        f"{percent(result['double'])} ({result['n_pairs']} pairs), band single {percent(result['band_single'])}, "
        f"band double {percent(result['band_double'])} ({result['band_n_pairs']} pairs)"
    )


def print_stream(name: str, report: dict) -> None:
    onset = report["onset_difference_samples"]
    print(f"  streams, {name}:")
    print(
        f"    {report['matched_taps']} of {report['labelled_taps']} labelled taps found, "
        f"{report['detections_without_label']} detections without a label in the labelled takes, "
        f"{report['detections_in_noise_takes']} detections in the noise takes, {report['dropped_taps']} dropped"
    )
    print(
        f"    onset difference: median {onset['median']:+.2f}, 95 % within {onset['percentile_95_absolute']:.2f} "
        f"samples; same microphone window on {report['same_microphone_window']} taps; IMU start difference "
        f"{report['imu_start_difference_samples']}"
    )
    print(accuracy_line("firmware code", report["firmware"]))
    if "host_int8_same_taps" in report:
        print(accuracy_line("host int8, same taps", report["host_int8_same_taps"]))
        print(
            f"    same zone as the host int8 model: {report['same_zone_as_host_int8']} of {report['matched_taps']} "
            f"taps; with the host windows: {report['same_zone_with_the_host_windows']} of "
            f"{report['taps_with_the_host_windows']}"
        )
    print(
        f"    online double taps: {report['online_double_taps']}, accuracy {percent(report['online_double_accuracy'])}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--work", type=Path, required=True, help="folder for the stream files and the report")
    parser.add_argument("--binary", type=Path, help="inference-check binary (default: build it with cargo)")
    parser.add_argument("--cross-session", help="also replay the labelled takes of this session with the final fit")
    parser.add_argument("--threshold-db", type=float, help="threshold of the detector (default: as the firmware)")
    parser.add_argument("--firmware-self-test", type=Path, help="write the self-test files of the firmware here")
    parser.add_argument("--only", help="use only the fit with this name (for example final)")
    parser.add_argument("--skip-streams", action="store_true", help="compare the windows only")
    arguments = parser.parse_args(argv)

    binary = resolve_binary(arguments.binary)
    detector = [] if arguments.threshold_db is None else ["--threshold-db", str(arguments.threshold_db)]
    fits = sorted(path.parent for path in arguments.fits.glob("*/taps.json"))
    if arguments.only:
        fits = [fit for fit in fits if fit.name == arguments.only]
    if not fits:
        parser.error(f"no fit under {arguments.fits}")
    report: dict = {"fits": {}}
    takes = None
    held_out = {"static": [], "running": [], "host": []}
    for fit in fits:
        export = arguments.exports / fit.name
        statistics = statistics_options(json.loads((fit / "statistics.json").read_text()))
        labels = fit_labels(fit)
        if takes is None and not arguments.skip_streams:
            takes = Takes(arguments.data, labels["session"], labels["board"], arguments.work / "streams")
        windows, reference, same = window_parity(binary, fit, export, arguments.work / fit.name)
        entry = {"windows": windows, "streams": {}}
        print(f"{fit.name}:")
        print(
            f"  windows: {windows['taps']} taps; largest input difference {windows['audio_input_max_difference']:.2e} "
            f"(microphone), {windows['imu_input_max_difference']:.2e} (IMU), "
            f"{windows['log_energy_max_difference']:.2e} (log-energy); int8 inputs that differ: "
            f"{windows['audio_int8_inputs_different']} of {windows['audio_int8_inputs']} (microphone), "
            f"{windows['imu_int8_inputs_different']} of {windows['imu_int8_inputs']} (IMU); equal probabilities on "
            f"{windows['taps_with_equal_probabilities']} taps, equal zone on {windows['taps_with_equal_zone']}"
        )
        if arguments.firmware_self_test and fit.name == "final":
            write_self_test(fit, reference, arguments.firmware_self_test, usable=same)
        for name, options in () if arguments.skip_streams else (("static", ["--no-adapt"]), ("running", [])):
            events = takes.replay(binary, export, statistics + options + detector)
            entry["streams"][name] = stream_parity(takes, events, labels, reference)
            print_stream(f"{name} statistics", entry["streams"][name])
            if fit.name != "final":
                held_out[name].append(entry["streams"][name]["firmware"])
        if fit.name != "final" and not arguments.skip_streams:
            held_out["host"].append(entry["streams"]["static"]["host_int8_all_taps"])
        report["fits"][fit.name] = entry
    if held_out["host"]:
        keys = ("single", "double", "band_single", "band_double")
        report["held_out_mean"] = {
            name: {key: float(np.mean([result[key] for result in results])) for key in keys}
            for name, results in held_out.items()
        }
        print("held-out taps, mean of the folds:")
        for name, title in (
            ("host", "host int8 model, host windows"),
            ("static", "firmware code, training statistics"),
            ("running", "firmware code, running statistics"),
        ):
            values = report["held_out_mean"][name]
            print(f"  {title}: " + ", ".join(f"{key} {percent(values[key])}" for key in keys))
    if arguments.cross_session and not arguments.skip_streams:
        final = arguments.fits / "final"
        board = json.loads((final / "taps.json").read_text())["board"]
        other = Takes(arguments.data, arguments.cross_session, board, arguments.work / "streams-cross-session")
        labels = csv_labels(arguments.data, arguments.cross_session, board)
        statistics = statistics_options(json.loads((final / "statistics.json").read_text()))
        report["cross_session"] = {}
        print(f"cross-session, final fit on {arguments.cross_session}:")
        for name, options in (
            ("static", ["--no-adapt"]),
            ("running", []),
            ("running_prior_4", ["--prior-taps", "4"]),
            ("running_prior_64", ["--prior-taps", "64"]),
        ):
            events = other.replay(binary, arguments.exports / "final", statistics + options + detector)
            report["cross_session"][name] = stream_parity(other, events, labels, None)
            print_stream(name, report["cross_session"][name])
    (arguments.work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
