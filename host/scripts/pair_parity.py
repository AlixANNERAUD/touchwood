"""Compare the two-board firmware (`firmware/inference`, roles main and secondary) with the host pipeline.

Run from `host/` in the export environment, after `scripts/train_single_board.py --boards AB` and
`scripts/export_torch_cnn.py`:

```sh
PYTHONPATH=src uv run --project firmware-export --group export python scripts/pair_parity.py \\
    --fits "$fits" --exports "$exports" --data data/raw --work "$work"
```

`--fits` holds one folder for each fit (`final`, `fold0`, ...), and `--exports` a folder with the same
name for each fit, with the three `.tflite` parts. The script runs the modes `pair-windows` and `pair` of
`host/inference-check`, which compiles the pipeline source of the firmware for the PC. One process runs
both boards: the secondary board makes its message for each tap, the message goes through its text line,
and the main board matches it to its own tap and runs the head.

For each fit, on its test taps:

1. Windows. The firmware code gets the raw windows of the two boards from the host loader and the time
   difference of the host. The script compares the head inputs and the zone probabilities with the int8
   model on the builtin kernels of LiteRT.
2. Streams. The firmware code gets each take as the two boards receive it: the microphone blocks with
   their hardware times (the sync frames of the recording), and the IMU frames, in the order of their
   arrival on the PC. Each board detects its taps, cuts its windows and converts its onset to the shared
   clock. The script matches the taps that both boards heard to the taps of the host loader within 30 ms,
   and compares the time differences and the zones. The replay runs two times: with the statistics of the
   training taps, and with the adaptation of the firmware (the first 64 taps).

The accuracy of the `final` fit is not a result: its test taps are its training taps. The accuracy of the
`fold<k>` fits is a result.

`--firmware-self-test DIRECTORY` writes the stored taps of the self-tests of the two roles from the
`final` fit: `self_test_secondary.bin` and `self_test_main.bin`. Give `firmware/inference/models/pair`.
`--only NAME` uses one fit. `--skip-streams` compares the windows only.

The report goes to `--work/report.json`, and a summary to stdout.
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
from inference_parity import MATCH_SAMPLES, accuracies, accuracy_line, match_one_to_one, percent, resolve_binary

BLOCK = 256
ZONES = 8
MESSAGE_VERSION = 1
MESSAGE_BYTES = 64
AUDIO_EMBEDDING, IMU_EMBEDDING = 32, 16


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE, as `pipeline/pair.rs`."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def encode_message(board: int, audio: np.ndarray, imu: np.ndarray, log_energy: float) -> bytes:
    """The message block of a board for one tap, with the counter, the onset and the level at zero."""
    body = struct.pack("<BBHIfBB", MESSAGE_VERSION, board, 0, 0, log_energy, 0, 0)
    body += np.asarray(audio, dtype=np.int8).tobytes() + np.asarray(imu, dtype=np.int8).tobytes()
    if len(body) != MESSAGE_BYTES - 2:
        raise ValueError("the embeddings do not have the sizes of the message")
    return body + struct.pack("<H", crc16(body))


def statistics_file(statistics: dict, path: Path) -> list[str]:
    """Write the statistics of a fit for `inference-check` and return its option."""
    numbers = []
    for board in statistics["boards"]:
        numbers += statistics["board_statistics"][board]["mean"] + statistics["board_statistics"][board]["variance"]
    numbers += statistics["time"]["mean"] + statistics["time"]["variance"]
    path.write_text("\n".join(repr(float(value)) for value in numbers) + "\n")
    return ["--pair-statistics", str(path)]


def load_fit(fit: Path, export: Path):
    """The model, the int8 parts, the test inputs and the test taps of a fit."""
    import torch

    from touchwood.torch_cnn import TouchwoodCNN

    saved = torch.load(fit / "fit.pt", weights_only=True, map_location="cpu")
    model = TouchwoodCNN(**saved["construction"]).eval()
    model.load_state_dict(saved["weights"])
    with np.load(fit / "test.npz") as test:
        inputs = dict(test)
    parts = {path.stem: path.read_bytes() for path in sorted(export.glob("*.tflite"))}
    taps = json.loads((fit / "taps.json").read_text())
    return model, parts, inputs, taps


def window_parity(binary: Path, fit: Path, export: Path, work: Path, self_test: Path | None = None):
    """Compare the firmware code with the host on the raw windows of the test taps of one fit.

    Returns the report and the int8 zone probabilities of LiteRT. With `self_test`, also writes the
    stored taps of the self-tests of the firmware into that folder.
    """
    from touchwood.export import TFLiteModel
    from touchwood.torch_export import _fused_inputs, builtin_interpreter

    model, parts, inputs, taps = load_fit(fit, export)
    boards = taps["boards"]
    statistics = json.loads((fit / "statistics.json").read_text())
    difference = np.asarray(
        [[np.nan if value is None else value for value in row] for row in taps["time_difference"]], dtype="<f8"
    )
    with np.load(fit / "windows.npz") as windows:
        raw = {
            board: np.concatenate(
                [
                    windows[f"audio_{board}"].reshape(len(difference), -1),
                    windows[f"imu_{board}"].reshape(len(difference), -1),
                ],
                axis=1,
            ).astype("<i2")
            for board in boards
        }
    count = len(difference)
    work.mkdir(parents=True, exist_ok=True)
    records = b"".join(
        b"".join(raw[board][tap].tobytes() for board in boards) + difference[tap].tobytes() for tap in range(count)
    )
    (work / "pair-windows.bin").write_bytes(records)
    options = statistics_file(statistics, work / "statistics.txt")
    subprocess.run(
        [str(binary), "pair-windows", str(export), str(work / "pair-windows.bin"), str(work / "pair-output.bin")]
        + options,
        check=True,
        capture_output=True,
    )
    output = np.fromfile(work / "pair-output.bin", dtype="<f4").reshape(count, -1)
    firmware_head, firmware_scores = output[:, :-ZONES], output[:, -ZONES:]

    encoders = {
        name: TFLiteModel(content, interpreter_factory=builtin_interpreter)
        for name, content in parts.items()
        if name != "head"
    }
    head = TFLiteModel(parts["head"], interpreter_factory=builtin_interpreter)
    host_head = _fused_inputs(model, inputs, encoders)
    reference_scores = head(host_head)
    different = head.quantize(host_head) != head.quantize(firmware_head)
    same_scores = (firmware_scores == reference_scores).all(axis=1)
    report = {
        "taps": count,
        "head_inputs": int(different.size),
        "head_int8_inputs_different": int(different.sum()),
        "head_input_max_difference": float(np.abs(host_head - firmware_head).max()),
        "time_input_max_difference": float(np.abs(host_head[:, -1] - firmware_head[:, -1]).max()),
        "taps_with_equal_probabilities": int(same_scores.sum()),
        "probability_max_difference": float(np.abs(firmware_scores - reference_scores).max()),
        "taps_with_equal_zone": int((firmware_scores.argmax(axis=1) == reference_scores.argmax(axis=1)).sum()),
    }
    if self_test is not None:
        # The head ends in a softmax: its int8 output has the scale 1/256 and the zero point -128.
        expected = np.rint(reference_scores.astype(np.float64) * 256.0) - 128.0
        usable = same_scores & np.isfinite(difference).all(axis=1)
        if not usable.any():
            raise ValueError("no tap has the same firmware and LiteRT output")
        # The tap with the most outputs above the zero point makes the comparison more sensitive.
        tap = int(np.argmax(np.where(usable, (expected > -128).sum(axis=1), -1)))
        secondary, main = boards[0], boards[-1]

        def steps(part: str, key: str) -> np.ndarray:
            encoder = encoders[part]
            return encoder.run(encoder.quantize(inputs[key][tap][None]))

        message = encode_message(
            0,
            steps("audio_encoder", f"audio_{secondary}"),
            steps("imu_encoder", f"imu_{secondary}"),
            float(inputs[f"loge_{secondary}"][tap, 0]),
        )
        self_test.mkdir(parents=True, exist_ok=True)
        (self_test / "self_test_secondary.bin").write_bytes(raw[secondary][tap].tobytes() + message)
        (self_test / "self_test_main.bin").write_bytes(
            raw[main][tap].tobytes() + message + difference[tap].tobytes() + expected[tap].astype(np.int8).tobytes()
        )
    return report, reference_scores


# --------------------------------------------------------------------------- streams


def board_records(take: dict, board: int) -> list[tuple[float, int, int, bytes]]:
    """The records of one board of a take: (arrival time in seconds, order, board, bytes without the time)."""
    sequence = take["seq"].astype(np.int64)
    if np.any(np.diff(sequence) != 1):
        raise ValueError("the take has gaps in the microphone blocks")
    audio = take["audio"].astype("<i2")
    imu = take["imu"].astype("<i2")
    audio_time = np.unwrap(take["audio_timestamp"].astype(np.float64), period=2.0**32)
    imu_time = np.unwrap(take["imu_frame_timestamp"].astype(np.float64), period=2.0**32)
    imu_time += 2.0**32 * np.round((audio_time[0] - imu_time[0]) / 2.0**32)
    # Board time to PC time: a line through the arrival times of the microphone blocks. The two boards
    # of a take share the PC clock, so this orders their records as the PC received them.
    to_host = np.polyfit(audio_time, take["audio_host_time"].astype(np.float64), 1)
    sync = {int(seq): index for index, seq in enumerate(take["sync_seq"])}
    lengths = take["imu_frame_len"].astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    records = []
    for block, time in enumerate(audio_time):
        host = float(np.polyval(to_host, time))
        timestamp = int(take["audio_timestamp"][block])
        index = sync.get(int(sequence[block]))
        if index is not None:
            payload = struct.pack(
                "<IHI",
                int(take["sync_end_ticks"][index]),
                int(take["sync_frame"][index]),
                int(take["sync_sof_ticks"][index]),
            )
            records.append((host, 1, board, 3, timestamp, 1, payload))
        samples = audio[block * BLOCK : (block + 1) * BLOCK]
        records.append((host, 2, board, 1, timestamp, len(samples), samples.tobytes()))
    for frame, time in enumerate(imu_time):
        samples = imu[starts[frame] : starts[frame] + lengths[frame]]
        timestamp = int(take["imu_frame_timestamp"][frame])
        records.append((float(np.polyval(to_host, time)), 0, board, 2, timestamp, len(samples), samples.tobytes()))
    return records


def pair_stream(takes: list[dict]) -> bytes:
    """The records of the boards of one take for `inference-check pair`, in the order of arrival on the PC."""
    records = [record for board, take in enumerate(takes) for record in board_records(take, board)]
    # At equal times: the IMU first (the firmware reads the IMU channel first), then the hardware times
    # of a block, then the block.
    records.sort(key=lambda record: record[:3])
    start = records[0][0]
    out = bytearray()
    for host, _, board, kind, timestamp, count, payload in records:
        out += struct.pack("<BBQIH", kind, board, round((host - start) * 1e6), timestamp, count) + payload
    return bytes(out)


class PairTakes:
    """The takes of the boards of one session, as stream files in recording order."""

    def __init__(self, data: Path, session: str, boards: list[str], work: Path):
        self.streams = {}
        self.noise = set()
        work.mkdir(parents=True, exist_ok=True)
        first = sorted((data / session).glob(f"{boards[0]}_*.npz"), key=lambda path: path.stem.split("_")[-1])
        for path in first:
            _, *label, stamp = path.stem.split("_")
            key = ("_".join(label), stamp)
            paths = [path.with_name(f"{board}_{key[0]}_{stamp}.npz") for board in boards]
            stream = work / f"{''.join(boards)}_{key[0]}_{stamp}.stream"
            if not stream.exists():
                if not all(other.exists() for other in paths):
                    print(f"skip {key[0]}_{stamp}: a board has no file")
                    continue
                takes = []
                for other in paths:
                    with np.load(other) as take:
                        takes.append({name: take[name] for name in take.files})
                try:
                    stream.write_bytes(pair_stream(takes))
                except (ValueError, KeyError) as error:
                    print(f"skip {key[0]}_{stamp}: {error}")
                    continue
            self.streams[key] = stream
            if key[0].startswith("noise"):
                self.noise.add(key)
        self.keys = list(self.streams)

    def replay(self, binary: Path, export: Path, options: list[str]) -> dict:
        """Events of the firmware code for each take."""
        command = [str(binary), "pair", str(export), *(str(self.streams[key]) for key in self.keys), *options]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        events = {key: {"taps": [], "own_only": 0, "remote_only": 0} for key in self.keys}
        for line in result.stdout.splitlines():
            event = json.loads(line)
            take = events[self.keys[event["take"]]]
            if event["event"] == "tap":
                take["taps"].append(event)
            elif event["event"] == "end":
                take["end"] = event
            else:
                take[event["event"]] += 1
        return events


def stream_parity(takes: PairTakes, events: dict, taps: dict, reference_scores: np.ndarray) -> dict:
    """Match the taps of the firmware code to the test taps of a fit and compare them."""
    take_names = [f"{label}_{stamp}" for label, stamp in zip(taps["take_label"], taps["take_stamp"])]
    take_of = np.asarray(take_names)
    secondary, main = taps["boards"][0], taps["boards"][-1]
    onset = np.asarray(taps["onsets"][main], dtype=float)
    onset_secondary = np.asarray(taps["onsets"][secondary], dtype=float)
    host_difference = np.asarray([np.nan if row[0] is None else row[0] for row in taps["time_difference"]])
    zone = np.asarray(taps["zone"])
    outside = np.asarray(taps["outside_band"])
    pair = [(name, number) if number >= 0 else None for name, number in zip(take_names, taps["tap_pair"])]
    scores = np.full((len(onset), ZONES), np.nan)
    difference = np.full(len(onset), np.nan)
    onset_error = np.full((len(onset), 2), np.nan)
    online_double = np.zeros(len(onset), dtype=bool)
    online_zone = np.full(len(onset), -1)
    counts = {"own_only": 0, "remote_only": 0, "without_label": 0, "noise_taps": 0, "noise_single": 0, "dropped": 0}
    rates = []
    for key in takes.keys:
        take = events[key]
        counts["dropped"] += sum(take["end"]["dropped"])
        rates += take["end"]["ticks_per_frame"]
        if key in takes.noise:
            counts["noise_taps"] += len(take["taps"])
            counts["noise_single"] += take["own_only"] + take["remote_only"]
            continue
        rows = np.flatnonzero(take_of == f"{key[0]}_{key[1]}")
        if not len(rows):
            continue
        counts["own_only"] += take["own_only"]
        counts["remote_only"] += take["remote_only"]
        detected = np.asarray([tap["onset"] for tap in take["taps"]], dtype=float)
        match = match_one_to_one(detected, onset[rows], MATCH_SAMPLES)
        counts["without_label"] += int((match < 0).sum())
        for tap, reference in zip(take["taps"], match):
            if reference < 0:
                continue
            row = rows[reference]
            scores[row] = tap["probabilities"]
            difference[row] = tap["difference_ms"]
            onset_error[row] = (tap["onset"] - onset[row], tap["onset_secondary"] - onset_secondary[row])
            online_double[row] = tap["double"]
            online_zone[row] = tap["zone"]
    found = np.isfinite(scores[:, 0])
    kept_pair = [key for key, kept in zip(pair, found) if kept]
    error_us = 1000.0 * (difference - host_difference)[found & np.isfinite(host_difference)]
    same_onsets = (np.abs(onset_error) < 0.01).all(axis=1) & found
    exact_us = np.abs(1000.0 * (difference - host_difference)[same_onsets & np.isfinite(host_difference)])
    same_zone = scores[found].argmax(axis=1) == reference_scores[found].argmax(axis=1)
    second = found & online_double
    return {
        "labelled_taps": len(onset),
        "matched_taps": int(found.sum()),
        "taps_of_the_main_board_alone": counts["own_only"],
        "taps_of_the_secondary_board_alone": counts["remote_only"],
        "matched_taps_without_label": counts["without_label"],
        "matched_taps_in_noise_takes": counts["noise_taps"],
        "single_board_taps_in_noise_takes": counts["noise_single"],
        "dropped_taps": counts["dropped"],
        "time_difference_error_us": {
            "median": float(np.median(error_us)),
            "median_absolute": float(np.median(np.abs(error_us))),
            "percentile_95_absolute": float(np.percentile(np.abs(error_us), 95)),
            "maximum_absolute": float(np.abs(error_us).max()),
        },
        "time_difference_error_us_with_the_host_onsets": {
            "taps": int(same_onsets.sum()),
            "percentile_95_absolute": float(np.percentile(exact_us, 95)) if len(exact_us) else None,
            "maximum_absolute": float(exact_us.max()) if len(exact_us) else None,
        },
        "ticks_per_frame": {"minimum": float(min(rates)), "maximum": float(max(rates))},
        "firmware": accuracies(scores[found], zone[found], kept_pair, outside[found]),
        "host_int8_same_taps": accuracies(reference_scores[found], zone[found], kept_pair, outside[found]),
        "host_int8_all_taps": accuracies(reference_scores, zone, pair, outside),
        "same_zone_as_host_int8": int(same_zone.sum()),
        "online_double_taps": int(second.sum()),
        "online_double_accuracy": float((online_zone[second] == zone[second]).mean()) if second.any() else None,
    }


def print_stream(name: str, report: dict) -> None:
    error = report["time_difference_error_us"]
    exact = report["time_difference_error_us_with_the_host_onsets"]
    print(f"  streams, {name}:")
    print(
        f"    {report['matched_taps']} of {report['labelled_taps']} labelled taps heard by both boards; in the "
        f"labelled takes {report['taps_of_the_main_board_alone']} taps of the main board alone, "
        f"{report['taps_of_the_secondary_board_alone']} of the secondary board alone, "
        f"{report['matched_taps_without_label']} matched taps without a label; in the noise takes "
        f"{report['matched_taps_in_noise_takes']} matched taps"
    )
    print(
        f"    time difference against the host: median {error['median']:+.2f} us, 95 % within "
        f"{error['percentile_95_absolute']:.2f} us; with the host onsets ({exact['taps']} taps): 95 % within "
        f"{exact['percentile_95_absolute']} us, maximum {exact['maximum_absolute']} us"
    )
    print(accuracy_line("firmware code", report["firmware"]))
    print(accuracy_line("host int8, same taps", report["host_int8_same_taps"]))
    print(
        f"    same zone as the host int8 model: {report['same_zone_as_host_int8']} of {report['matched_taps']} taps; "
        f"online double taps: {report['online_double_taps']}, accuracy {percent(report['online_double_accuracy'])}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--work", type=Path, required=True, help="folder for the stream files and the report")
    parser.add_argument("--binary", type=Path, help="inference-check binary (default: build it with cargo)")
    parser.add_argument("--firmware-self-test", type=Path, help="write the self-test files of the firmware here")
    parser.add_argument("--only", help="use only the fit with this name (for example final)")
    parser.add_argument("--skip-streams", action="store_true", help="compare the windows only")
    arguments = parser.parse_args(argv)

    binary = resolve_binary(arguments.binary)
    fits = sorted(path.parent for path in arguments.fits.glob("*/taps.json"))
    if arguments.only:
        fits = [fit for fit in fits if fit.name == arguments.only]
    if not fits:
        parser.error(f"no fit under {arguments.fits}")
    report: dict = {"fits": {}}
    takes = None
    held_out: dict = {"static": [], "adapted": [], "host": []}
    for fit in fits:
        export = arguments.exports / fit.name
        work = arguments.work / fit.name
        self_test = arguments.firmware_self_test if fit.name == "final" else None
        windows, reference = window_parity(binary, fit, export, work, self_test)
        entry = {"windows": windows, "streams": {}}
        print(f"{fit.name}:")
        print(
            f"  windows: {windows['taps']} taps; int8 head inputs that differ: "
            f"{windows['head_int8_inputs_different']} of {windows['head_inputs']}; largest difference of the time "
            f"input {windows['time_input_max_difference']:.2e}; equal probabilities on "
            f"{windows['taps_with_equal_probabilities']} taps, equal zone on {windows['taps_with_equal_zone']}"
        )
        if not arguments.skip_streams:
            taps = json.loads((fit / "taps.json").read_text())
            if takes is None:
                takes = PairTakes(arguments.data, taps["session"], taps["boards"], arguments.work / "streams")
            statistics = ["--pair-statistics", str(work / "statistics.txt")]
            for name, options in (("static", ["--no-adapt"]), ("adapted", [])):
                events = takes.replay(binary, export, statistics + options)
                entry["streams"][name] = stream_parity(takes, events, taps, reference)
                print_stream(f"{name} statistics", entry["streams"][name])
                if fit.name != "final":
                    held_out[name].append(entry["streams"][name]["firmware"])
            if fit.name != "final":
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
            ("adapted", "firmware code, adaptation of the first 64 taps"),
        ):
            values = report["held_out_mean"][name]
            print(f"  {title}: " + ", ".join(f"{key} {percent(values[key])}" for key in keys))
    arguments.work.mkdir(parents=True, exist_ok=True)
    (arguments.work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
