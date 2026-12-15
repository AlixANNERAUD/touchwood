"""Check the board benchmark script without a board: parsing, checksums, report, serial reading."""

import csv
import importlib.util
import json
import os
import sys
import threading
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name):
    specification = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module  # the dataclasses of the script look their module up
    specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def benchmark():
    return load_script("board_benchmark")


@pytest.fixture(scope="module")
def expected(benchmark):
    return json.loads(benchmark.EXPECTED.read_text())


def board_log(benchmark, expected, *, damage=None, skip=None):
    """The lines that the firmware prints, built from the expected checksums.

    `damage` is a part key whose first checksum is changed. `skip` is a part key that the board does not print.
    """
    lines = ["benchmark version=1 board=0123456789abcdef clock_hz=64000000 runs=100 memory_bytes=40960"]
    for width in benchmark.WIDTHS:
        for name in benchmark.PARTS:
            key = benchmark.key(width, name)
            if key == skip:
                continue
            entry = expected["parts"][key]
            checksums = list(entry["fnv1a"])
            if key == damage:
                checksums[0] = "deadbeef"
            lines.append(
                f"part width={width} name={name} tflite_bytes={entry['tflite_bytes']} input_bytes={entry['input_bytes']} "
                f"output_bytes={entry['output_bytes']} graph_bytes=2000 context_bytes=9000 arena_used=11008 "
                "arena_capacity=40960 operators=2"
            )
            lines.append(
                f"time width={width} name={name} runs=100 cycles_min=64000 cycles_mean=64100.50 cycles_max=65000 "
                "cycles_first=70000 us_min=1000.00 us_mean=1001.57 us_max=1015.62"
            )
            lines.append(f"output width={width} name={name} fnv1a={','.join(checksums)} stable=1 hex={entry['hex']}")
            lines.append(f"operator width={width} name={name} index=0 kernel=cmsis-nn/conv2d_s8 cycles=60000")
            lines.append(f"operator width={width} name={name} index=1 kernel=rust/reshape cycles=4000")
    lines.append("end")
    return "\r\n".join(lines) + "\r\n"


def test_input_and_checksum_match_the_firmware_functions(benchmark):
    # Values of `fill_input` and `fnv1a` in firmware/benchmark/src/main.rs, compiled for the PC.
    data = benchmark.fill_input(800, benchmark.SEEDS["audio_encoder"], 0, -1)
    assert list(data[:6]) == [252, 3, 255, 248, 3, 248]
    assert benchmark.fnv1a(data) == 0x03BEBD8C
    data = benchmark.fill_input(149, benchmark.SEEDS["head"], 4, -21)
    assert list(data[:6]) == [11, 218, 35, 205, 213, 98]
    assert benchmark.fnv1a(data) == 0xB19E2277
    assert benchmark.fnv1a(b"") == 0x811C9DC5
    assert benchmark.fnv1a(b"a") == 0xE40C292C


def test_expected_file_matches_the_models(benchmark, expected):
    assert expected["amplitudes"] == list(benchmark.AMPLITUDES)
    assert set(expected["parts"]) == {benchmark.key(w, n) for w in benchmark.WIDTHS for n in benchmark.PARTS}
    for key, entry in expected["parts"].items():
        model = (benchmark.MODELS / f"{key}.tflite").read_bytes()
        assert entry["tflite_bytes"] == len(model), f"{key}: expected.json is older than the model"
        assert len(entry["fnv1a"]) == len(benchmark.AMPLITUDES)
        assert len(bytes.fromhex(entry["hex"])) == entry["output_bytes"]
        if "nanoglia_pc_fnv1a" in entry:
            assert entry["nanoglia_pc_fnv1a"] == entry["fnv1a"], f"{key}: nanoglia and LiteRT differ on the PC"


def test_expected_file_is_what_litert_computes(benchmark, expected, tmp_path):
    pytest.importorskip("ai_edge_litert")
    again = benchmark.prepare(benchmark.MODELS, None, tmp_path)
    for key, entry in again["parts"].items():
        assert entry["fnv1a"] == expected["parts"][key]["fnv1a"], key
        assert entry["hex"] == expected["parts"][key]["hex"], key


def test_parse_a_complete_session(benchmark, expected):
    session = benchmark.parse_text(board_log(benchmark, expected))
    assert session.finished
    assert (session.board, session.runs, session.clock_hz) == ("0123456789abcdef", 100, 64_000_000)
    assert len(session.results) == 6
    result = session.results["width-2/audio_encoder"]
    assert result.fields["arena_used"] == "11008"
    assert result.fields["us_mean"] == "1001.57"
    assert result.operators == [(0, "cmsis-nn/conv2d_s8", 60000), (1, "rust/reshape", 4000)]
    assert benchmark.checksum_status(result, expected["parts"]["width-2/audio_encoder"]) == "ok"


def test_parse_ignores_noise_and_reads_an_error_line(benchmark):
    session = benchmark.parse_text(
        "\x00garbage\r\nerror width=2 name=audio_encoder message=the arena is too small: needs 41000 B\r\nend\r\n"
    )
    assert session.results["width-2/audio_encoder"].error == "the arena is too small: needs 41000 B"
    assert session.finished


def test_checksum_states(benchmark, expected):
    key = "width-1/head"
    reference = expected["parts"][key]
    result = benchmark.Result(1, "head", {"fnv1a": ",".join(reference["fnv1a"]), "stable": "1"})
    assert benchmark.checksum_status(result, reference) == "ok"
    assert benchmark.checksum_status(result, None) == "no-reference"
    result.fields["stable"] = "0"
    assert benchmark.checksum_status(result, reference) == "unstable"
    result.fields.update(stable="1", fnv1a="deadbeef," + ",".join(reference["fnv1a"][1:]))
    assert benchmark.checksum_status(result, reference) == "MISMATCH"
    # Only the nanoglia runtime on the PC gives this output: a known rounding difference, not a failure of the board.
    other = dict(reference, nanoglia_pc_fnv1a=["deadbeef", *reference["fnv1a"][1:]])
    assert benchmark.checksum_status(result, other) == "nanoglia-pc"
    result.error = "load failed"
    assert benchmark.checksum_status(result, reference) == "error"


def test_first_difference(benchmark):
    assert "byte 1: board -128, expected 5" in benchmark.first_difference("0580", "0505")
    assert "no difference" in benchmark.first_difference("0505", "0505")


def test_report_files_and_exit_code(benchmark, expected, tmp_path, capsys):
    log = tmp_path / "board.log"
    log.write_text(board_log(benchmark, expected))
    output = tmp_path / "report"
    assert benchmark.main(["run", "--input", str(log), "--output", str(output)]) == 0
    (report,) = output.glob("*.md")
    text = report.read_text()
    assert "| 1 | `audio_encoder` |" in text
    assert "| 2 | `head` |" in text
    assert "All checksums equal the LiteRT reference" in text
    assert "## One tap on one board" in text
    # Width 2, 3 boards: 3 x 1001.57 for the audio encoders and the same for the IMU encoders, plus the head.
    assert "| 2 | 3005 | 3005 | 1002 | 7011 |" in text
    (table,) = output.glob("*.csv")
    with table.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert rows[0]["board"] == "0123456789abcdef"
    assert {row["checksum"] for row in rows} == {"ok"}
    assert len(list(output.glob("*.log"))) == 1


def test_a_wrong_checksum_fails_the_run(benchmark, expected, tmp_path):
    log = tmp_path / "board.log"
    log.write_text(board_log(benchmark, expected, damage="width-2/imu_encoder"))
    output = tmp_path / "report"
    assert benchmark.main(["run", "--input", str(log), "--output", str(output)]) == 1
    text = next(output.glob("*.md")).read_text()
    assert "MISMATCH" in text
    assert "width 2, `imu_encoder`: the checksums deadbeef" in text


def test_a_missing_part_fails_the_run(benchmark, expected, tmp_path):
    log = tmp_path / "board.log"
    log.write_text(board_log(benchmark, expected, skip="width-1/head"))
    output = tmp_path / "report"
    assert benchmark.main(["run", "--input", str(log), "--output", str(output)]) == 1
    assert "the board printed nothing" in next(output.glob("*.md")).read_text()


def test_read_session_from_a_serial_port(benchmark, expected):
    """A pseudo-terminal stands in for the board: the reader stops at the `end` line."""
    pytest.importorskip("serial")
    import pty

    master, slave = pty.openpty()
    name = os.ttyname(slave)
    log = board_log(benchmark, expected)

    def board():
        data = log.encode()
        for start in range(0, len(data), 61):  # USB packets of 64 bytes cut the lines anywhere
            os.write(master, data[start : start + 61])

    writer = threading.Timer(0.3, board)
    writer.start()
    try:
        session, text = benchmark.read_session(name, timeout=10, echo=False)
    finally:
        writer.join()
        os.close(master)
        os.close(slave)
    assert session.finished
    assert len(session.results) == 6
    assert "end" in text.splitlines()


def test_read_session_asks_for_a_new_pass_when_the_board_is_silent(benchmark, expected, monkeypatch):
    """Another program holds the port open, so DTR does not rise: the script pulses DTR and the pass starts."""
    serial = pytest.importorskip("serial")
    log = board_log(benchmark, expected).encode()

    class Board:
        """A port that stays silent until DTR goes low and high again."""

        def __init__(self, *arguments, **keywords):
            self.pulses = []
            self.pending = b""
            self._dtr = True

        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            return False

        def reset_input_buffer(self):
            pass

        @property
        def dtr(self):
            return self._dtr

        @dtr.setter
        def dtr(self, value):
            self.pulses.append(value)
            if value and self.pulses[-2:] == [False, True]:
                self.pending = log

        def read(self, size):
            chunk, self.pending = self.pending[:size], self.pending[size:]
            if not chunk:
                import time

                time.sleep(0.05)
            return chunk

    monkeypatch.setattr(serial, "Serial", Board)
    session, _text = benchmark.read_session("fake", timeout=30, echo=False, silence=0.2)
    assert session.finished and session.board == "0123456789abcdef"
    assert len(session.results) == 6
