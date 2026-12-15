"""Check the board benchmark script without a board: parsing, checksums, report, serial reading."""

import csv
import importlib.util
import json
import os
import sys
import threading
import time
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


def board_log(benchmark, expected, *, damage=None, skip=None, end=True):
    """The lines that the firmware prints, built from the expected checksums.

    `damage` is a part key whose first checksum is changed. `skip` is a part key that the board does not print.
    The board prints each part twice: with the flash instruction cache off, then on.
    """
    lines = [
        "benchmark version=1 board=0123456789abcdef clock_hz=64000000 runs=100 memory_bytes=65536 cache_at_start=0"
    ]
    for width in benchmark.WIDTHS:
        for name in benchmark.PARTS:
            key = benchmark.key(width, name)
            if key == skip:
                continue
            entry = expected["parts"][key]
            checksums = list(entry["fnv1a"])
            if key == damage:
                checksums[0] = "deadbeef"
            for cache, cycles in (("off", 128000), ("on", 64000)):
                where = f"width={width} name={name} cache={cache}"
                lines.append(
                    f"part {where} tflite_bytes={entry['tflite_bytes']} input_bytes={entry['input_bytes']} "
                    f"output_bytes={entry['output_bytes']} graph_bytes=2000 context_bytes=9000 arena_used=11008 "
                    "arena_capacity=65536 operators=2"
                )
                lines.append(
                    f"time {where} runs=100 cycles_min={cycles} cycles_mean={cycles}.50 cycles_max={cycles + 1000} "
                    f"cycles_first={cycles + 6000} us_min={cycles / 64:.2f} us_mean={cycles / 64:.2f} "
                    f"us_max={(cycles + 1000) / 64:.2f}"
                )
                lines.append(f"output {where} fnv1a={','.join(checksums)} stable=1 hex={entry['hex']}")
                lines.append(f"operator {where} index=0 kernel=cmsis-nn/conv2d_s8 cycles=60000")
                lines.append(f"operator {where} index=1 kernel=rust/reshape cycles=4000")
    if end:
        lines.append("end")
    return "\r\n".join(lines) + "\r\n"


def test_input_and_checksum_match_the_firmware_functions(benchmark):
    # Values of `fill_input` and `fnv1a` in firmware/benchmark/src/parts.rs, compiled for the PC.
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
    assert session.cache_at_start == "0"
    assert len(session.results) == 12
    result = session.results["width-2/audio_encoder/on"]
    assert result.cache == "on"
    assert result.fields["arena_used"] == "11008"
    assert result.fields["us_mean"] == "1000.00"
    assert session.results["width-2/audio_encoder/off"].fields["us_mean"] == "2000.00"
    assert result.operators == [(0, "cmsis-nn/conv2d_s8", 60000), (1, "rust/reshape", 4000)]
    assert benchmark.checksum_status(result, expected["parts"]["width-2/audio_encoder"]) == "ok"


def test_parse_ignores_noise_and_reads_an_error_line(benchmark):
    session = benchmark.parse_text(
        "\x00garbage\r\n"
        "error width=2 name=audio_encoder cache=off message=the arena is too small: needs 41000 B\r\n"
        "part width=2 name=head cache=maybe tflite_bytes=1\r\nend\r\n"
    )
    assert session.results["width-2/audio_encoder/off"].error == "the arena is too small: needs 41000 B"
    # A line without a known cache state is ignored.
    assert len(session.results) == 1
    assert session.finished


def test_checksum_states(benchmark, expected):
    key = "width-1/head"
    reference = expected["parts"][key]
    result = benchmark.Result(1, "head", "on", {"fnv1a": ",".join(reference["fnv1a"]), "stable": "1"})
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


def test_parse_skips_a_cut_operator_line(benchmark):
    session = benchmark.parse_text("operator width=2 name=head cache=off index=0 kern\r\n")
    assert session.results["width-2/head/off"].operators == []


def test_replay_of_a_retried_log_keeps_only_the_last_attempt(benchmark, expected):
    complete = board_log(benchmark, expected)
    lines = complete.splitlines()
    partial = lines[: next(i for i, line in enumerate(lines) if line.startswith("part")) + 5]
    assert any(line.startswith("operator") for line in partial)
    session = benchmark.parse_text("\n".join(partial) + "\n" + complete)
    assert session.results == benchmark.parse_text(complete).results


def test_report_files_and_exit_code(benchmark, expected, tmp_path, capsys):
    log = tmp_path / "board.log"
    log.write_text(board_log(benchmark, expected))
    output = tmp_path / "report"
    assert benchmark.main(["run", "--input", str(log), "--output", str(output)]) == 0
    (report,) = output.glob("*.md")
    text = report.read_text()
    assert "| 1 | `audio_encoder` | off |" in text
    assert "| 2 | `head` | on |" in text
    assert "The cache was off at the start of the program." in text
    assert "All checksums equal the LiteRT reference" in text
    assert "## One tap on one board" in text
    # Width 2, 3 boards, cache on (1000 us): 3 audio encoders, 3 IMU encoders and the head. Cache off: 2000 us.
    assert "| 2 | on | 3000 | 3000 | 1000 | 7000 |" in text
    assert "| 2 | off | 6000 | 6000 | 2000 | 14000 |" in text
    (table,) = output.glob("*.csv")
    with table.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    assert [row["cache"] for row in rows[:2]] == ["off", "on"]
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
    assert "width 2, `imu_encoder`, cache on: the checksums deadbeef" in text


def test_a_missing_part_fails_the_run(benchmark, expected, tmp_path):
    log = tmp_path / "board.log"
    log.write_text(board_log(benchmark, expected, skip="width-1/head"))
    output = tmp_path / "report"
    assert benchmark.main(["run", "--input", str(log), "--output", str(output)]) == 1
    assert "width 1, `head`, cache off: the board printed nothing" in next(output.glob("*.md")).read_text()


def test_a_missing_end_line_fails_the_run(benchmark, expected, tmp_path, capsys):
    log = tmp_path / "board.log"
    log.write_text(board_log(benchmark, expected, end=False))
    output = tmp_path / "report"
    assert benchmark.main(["run", "--input", str(log), "--output", str(output)]) == 1
    assert "did not print the end line" in capsys.readouterr().err
    assert len(list(output.glob("*.md"))) == 1


def test_find_port_waits_for_a_port_that_appears(benchmark, tmp_path):
    port = tmp_path / "ttyACM9"
    threading.Timer(0.5, port.touch).start()
    assert benchmark.find_port(10, str(port)) == str(port)
    with pytest.raises(SystemExit, match="does not exist"):
        benchmark.find_port(0.3, str(tmp_path / "missing"))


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
    assert len(session.results) == 12
    assert "end" in text.splitlines()


class FakePort:
    """A port that sends `first` at once and `after_pulse` once DTR went low and high again."""

    def __init__(self, first=b"", after_pulse=b""):
        self.first = first
        self.after_pulse = after_pulse
        self.pulses = []
        self.pending = first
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
            self.pending = self.after_pulse

    def read(self, size):
        chunk, self.pending = self.pending[:size], self.pending[size:]
        if not chunk:
            time.sleep(0.05)
        return chunk


def install_fake_port(monkeypatch, **keywords):
    serial = pytest.importorskip("serial")
    port = FakePort(**keywords)
    monkeypatch.setattr(serial, "Serial", lambda *arguments, **options: port)
    return port


def test_read_session_asks_for_a_new_pass_when_the_board_is_silent(benchmark, expected, monkeypatch):
    """Another program holds the port open, so DTR does not rise: the script pulses DTR and the pass starts."""
    port = install_fake_port(monkeypatch, after_pulse=board_log(benchmark, expected).encode())
    session, _text = benchmark.read_session("fake", timeout=30, echo=False, silence=0.2)
    assert port.pulses == [False, True]
    assert session.finished and session.board == "0123456789abcdef"
    assert len(session.results) == 12


def test_read_session_does_not_pulse_when_bytes_arrive(benchmark, monkeypatch):
    """A slow start with some bytes is not silence: the script keeps reading until the timeout."""
    port = install_fake_port(monkeypatch, first=b"benchmark version=1")
    session, _text = benchmark.read_session("fake", timeout=1.5, echo=False, silence=0.2)
    assert port.pulses == []
    assert not session.finished


def test_read_session_writes_the_log_while_reading_and_skips_unreadable_lines(
    benchmark, expected, monkeypatch, tmp_path
):
    lines = "benchmark version=1 board=x clock_hz=abc\r\n" + board_log(benchmark, expected)
    install_fake_port(monkeypatch, first=lines.encode())
    log = tmp_path / "board.log"
    with log.open("w") as handle:
        session, _text = benchmark.read_session("fake", timeout=10, echo=False, attempts=1, log=handle)
        # The file already holds every line, before it is closed.
        assert "clock_hz=abc" in log.read_text()
        assert log.read_text().splitlines()[-1] == "end"
    assert session.finished
    assert len(session.results) == 12


def test_a_run_keeps_the_log_when_the_read_is_interrupted(benchmark, expected, monkeypatch, tmp_path):
    install_fake_port(monkeypatch, first=board_log(benchmark, expected, end=False).encode())

    original = benchmark.parse_line
    count = {"lines": 0}

    def parse_then_interrupt(session, line):
        count["lines"] += 1
        if count["lines"] > 5:
            raise KeyboardInterrupt
        original(session, line)

    monkeypatch.setattr(benchmark, "parse_line", parse_then_interrupt)
    monkeypatch.setattr(benchmark, "find_port", lambda *arguments: "fake")
    output = tmp_path / "report"
    with pytest.raises(KeyboardInterrupt):
        benchmark.main(["run", "--output", str(output), "--expected", str(tmp_path / "none.json")])
    (log,) = output.glob("*.log")
    assert len(log.read_text().splitlines()) == 6
