"""Time and memory of the int8 CNN parts on the board: expected checksums, serial reading, report.

Two steps. The first runs on the PC before the lab session. The second runs in the lab.

`prepare` runs the six `.tflite` parts of `firmware/benchmark/models` on the fixed inputs of the
firmware with the LiteRT builtin kernels and writes `firmware/benchmark/models/expected.json`.
It needs the export environment (LiteRT), and the `nanoglia-check` binary to also record the
output of the nanoglia kernels on the PC:

```sh
PYTHONPATH=src uv run --project firmware-export --group export python scripts/board_benchmark.py prepare
```

`run` reads the serial port of the board that runs the `benchmark` firmware, compares the output
checksums with `expected.json` and writes a Markdown table and a CSV file. It needs only
`pyserial` and the standard library:

```sh
uv run python scripts/board_benchmark.py run
```

The fixed inputs of each part are the byte sequences of `fill_input` in `firmware/benchmark/src/parts.rs`.
The board measures each part twice, with the flash instruction cache off and then on (`cache=off`, `cache=on`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TextIO

HOST = Path(__file__).resolve().parents[1]
REPOSITORY = HOST.parent
MODELS = REPOSITORY / "firmware" / "benchmark" / "models"
EXPECTED = MODELS / "expected.json"
NANOGLIA_CHECK = HOST / "nanoglia-check"
DEFAULT_OUTPUT = HOST / "results" / "board-benchmark"

WIDTHS = (1, 2)
PARTS = ("audio_encoder", "imu_encoder", "head")
# The seeds of `firmware/benchmark/src/parts.rs`: the ASCII codes of "AUDI", "IMU " and "HEAD".
SEEDS = {"audio_encoder": 0x41554449, "imu_encoder": 0x494D5520, "head": 0x48454144}
# Noise of each input in int8 steps around the zero point of the input tensor, as in the firmware.
AMPLITUDES = (8, 16, 32, 64, 128)
# The USB identifiers of the touchwood firmware (`firmware/board`) and its product name.
USB_VENDOR = 0x1209
USB_PRODUCT = 0x0001
PRODUCT = "touchwood benchmark"


def fill_input(length: int, seed: int, k: int, zero_point: int) -> bytes:
    """Input number `k` of a part, like `fill_input` of the firmware.

    xorshift32 (13, 17, 5) from `seed + k * 0x9E3779B9`. The top byte of each state, as a signed value
    `r`, gives the int8 value `zero_point + ((r * A) >> 7)`, clamped, with `A` = `AMPLITUDES[k]`.
    """
    state = (seed + k * 0x9E3779B9) & 0xFFFFFFFF
    out = bytearray(length)
    for index in range(length):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        noise = state >> 24
        noise = noise - 256 if noise > 127 else noise
        out[index] = max(-128, min(127, zero_point + ((noise * AMPLITUDES[k]) >> 7))) & 0xFF
    return bytes(out)


def fnv1a(data: bytes) -> int:
    """FNV-1a, 32 bits, like the firmware."""
    value = 0x811C9DC5
    for byte in data:
        value = ((value ^ byte) * 0x01000193) & 0xFFFFFFFF
    return value


# The states of the flash instruction cache (`NVMC.ICACHECNF.CACHEEN`) in which the board measures each part.
CACHES = ("off", "on")


def key(width: int, name: str) -> str:
    return f"width-{width}/{name}"


def result_key(width: int, name: str, cache: str) -> str:
    """Key of the board result of one part at one width in one cache state."""
    return f"{key(width, name)}/{cache}"


# Step 1: expected checksums.


def builtin_interpreter(model: bytes):
    """A LiteRT interpreter with the builtin kernels and no XNNPACK delegate, like the firmware requantisation."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    interpreter = Interpreter(
        model_content=model,
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interpreter.allocate_tensors()
    return interpreter


def input_details(interpreter) -> tuple[int, int]:
    """Number of bytes and zero point of the input tensor of a part."""
    import numpy as np

    (detail,) = interpreter.get_input_details()
    (output,) = interpreter.get_output_details()
    if detail["dtype"] != np.int8 or output["dtype"] != np.int8:
        raise ValueError("the parts must have int8 inputs and outputs")
    return int(np.prod(detail["shape"])), int(detail["quantization"][1])


def litert_output(interpreter, data: bytes) -> bytes:
    """Run one part on one input and return the raw int8 output."""
    import numpy as np

    (input_detail,) = interpreter.get_input_details()
    (output_detail,) = interpreter.get_output_details()
    values = np.frombuffer(data, dtype=np.int8)
    interpreter.set_tensor(input_detail["index"], values.reshape(input_detail["shape"]))
    interpreter.invoke()
    return interpreter.get_tensor(output_detail["index"]).astype(np.int8).tobytes()


def nanoglia_output(binary: Path, model_path: Path, inputs: list[bytes], work: Path) -> tuple[list[bytes], dict]:
    """Run one part on the nanoglia kernels of the PC: the raw output of each input, and the memory report."""
    input_file = work / "input.bin"
    output_file = work / "output.bin"
    input_file.write_bytes(b"".join(inputs))
    result = subprocess.run(
        [str(binary), str(model_path), str(input_file), str(output_file)],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(result.stdout.splitlines()[0])
    data = output_file.read_bytes()
    size = report["output_bytes"]
    return [data[index * size : (index + 1) * size] for index in range(len(inputs))], report


def resolve_binary(path: Path | None) -> Path | None:
    """The nanoglia-check binary: the given path, or one that already exists, else None."""
    if path is not None:
        if not path.exists():
            raise FileNotFoundError(f"no nanoglia-check binary at {path}")
        return path
    target_directory = os.environ.get("CARGO_TARGET_DIR")
    base = Path(target_directory) if target_directory else NANOGLIA_CHECK / "target"
    binary = base / "release" / "nanoglia-check"
    return binary if binary.exists() else None


def prepare(models: Path, binary: Path | None, work: Path) -> dict:
    """Compute the expected output of each part: LiteRT builtin kernels, and nanoglia on the PC if available."""
    work.mkdir(parents=True, exist_ok=True)
    expected: dict = {"version": 1, "amplitudes": list(AMPLITUDES), "parts": {}}
    for width in WIDTHS:
        for name in PARTS:
            path = models / f"width-{width}" / f"{name}.tflite"
            model = path.read_bytes()
            interpreter = builtin_interpreter(model)
            length, zero_point = input_details(interpreter)
            inputs = [fill_input(length, SEEDS[name], k, zero_point) for k in range(len(AMPLITUDES))]
            litert = [litert_output(interpreter, data) for data in inputs]
            entry = {
                "tflite_bytes": len(model),
                "input_bytes": length,
                "input_zero_point": zero_point,
                "output_bytes": len(litert[0]),
                "fnv1a": [f"{fnv1a(output):08x}" for output in litert],
                "hex": litert[0].hex(),
                "distinct_output_values": [len(set(output)) for output in litert],
            }
            if binary is not None:
                nanoglia, memory = nanoglia_output(binary, path, inputs, work)
                entry["nanoglia_pc_fnv1a"] = [f"{fnv1a(output):08x}" for output in nanoglia]
                entry["nanoglia_pc_hex"] = nanoglia[0].hex()
                entry["nanoglia_pc_arena_bytes"] = memory["arena_bytes"]
            expected["parts"][key(width, name)] = entry
    return expected


# Step 2: serial reading and report.


@dataclass
class Result:
    """What the board printed for one part at one width in one cache state."""

    width: int
    name: str
    cache: str
    fields: dict[str, str] = field(default_factory=dict)
    operators: list[tuple[int, str, int]] = field(default_factory=list)
    error: str | None = None


@dataclass
class Session:
    board: str = ""
    runs: int = 0
    clock_hz: int = 0
    memory_bytes: int = 0
    cache_at_start: str = ""
    results: dict[str, Result] = field(default_factory=dict)
    finished: bool = False


FIELD = re.compile(r"(\w+)=(\S*)")


def parse_line(session: Session, line: str) -> None:
    """Add one line of the firmware to the session. Unknown lines are ignored."""
    words = line.split()
    if not words:
        return
    kind = words[0]
    if kind == "end":
        session.finished = True
        return
    if kind == "benchmark":
        fields = dict(FIELD.findall(line))
        session.board = fields.get("board", "")
        session.runs = int(fields.get("runs", 0))
        session.clock_hz = int(fields.get("clock_hz", 0))
        session.memory_bytes = int(fields.get("memory_bytes", 0))
        session.cache_at_start = fields.get("cache_at_start", "")
        return
    if kind not in ("part", "time", "output", "operator", "error"):
        return
    if kind == "error":
        # The message holds spaces: it is the rest of the line.
        head, _, message = line.partition("message=")
        fields = dict(FIELD.findall(head))
    else:
        message = ""
        fields = dict(FIELD.findall(line))
    if "width" not in fields or "name" not in fields or fields.get("cache") not in CACHES:
        return
    width, name, cache = int(fields["width"]), fields["name"], fields["cache"]
    result = session.results.setdefault(result_key(width, name, cache), Result(width, name, cache))
    if kind == "error":
        result.error = message.strip()
    elif kind == "operator":
        if not all(key in fields for key in ("index", "kernel", "cycles")):
            return
        result.operators.append((int(fields["index"]), fields["kernel"], int(fields["cycles"])))
    else:
        result.fields.update({name: value for name, value in fields.items() if name not in ("width", "name", "cache")})


def parse_text(text: str, warn: bool = False) -> Session:
    """The session of a saved log. A log of a run that retried holds a partial attempt first: only the
    attempt after the last `benchmark` line is kept. Unreadable lines are skipped."""
    session = Session()
    for line in text.splitlines():
        if line.strip().startswith("benchmark"):
            session = Session()
        try:
            parse_line(session, line.strip())
        except ValueError:
            if warn:
                print(f"warning: unreadable line: {line[:80]!r}", file=sys.stderr)
    return session


def checksum_status(result: Result, expected: dict | None) -> str:
    """`ok` when the output equals the LiteRT one, `nanoglia-pc` when it equals only the nanoglia one on the PC."""
    if result.error is not None:
        return "error"
    if expected is None:
        return "no-reference"
    got = result.fields.get("fnv1a", "").split(",")
    if result.fields.get("stable") != "1":
        return "unstable"
    if got == expected["fnv1a"]:
        return "ok"
    if got == expected.get("nanoglia_pc_fnv1a"):
        return "nanoglia-pc"
    return "MISMATCH"


def first_difference(got_hex: str, expected_hex: str) -> str:
    """Describe where two int8 outputs differ, from their hexadecimal strings."""
    got = bytes.fromhex(got_hex)
    want = bytes.fromhex(expected_hex)
    for index, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return f"first difference at byte {index}: board {a - 256 if a > 127 else a}, expected {b - 256 if b > 127 else b}"
    return "same bytes, different lengths" if len(got) != len(want) else "no difference in the printed bytes"


COLUMNS = [
    "width",
    "part",
    "cache",
    "tflite_bytes",
    "arena_used",
    "arena_capacity",
    "runs",
    "us_min",
    "us_mean",
    "us_max",
    "cycles_min",
    "cycles_mean",
    "cycles_max",
    "cycles_first",
    "fnv1a",
    "checksum",
]


def rows(session: Session, expected: dict | None) -> list[dict]:
    """One row for each part and cache state, in the order of the width, of the part and of the cache."""
    table = []
    for width in WIDTHS:
        for name in PARTS:
            for cache in CACHES:
                result = session.results.get(result_key(width, name, cache))
                row = {"width": width, "part": name, "cache": cache}
                if result is None:
                    row["checksum"] = "missing"
                else:
                    reference = expected["parts"].get(key(width, name)) if expected else None
                    for column in COLUMNS[3:-1]:
                        row[column] = result.fields.get(column, "")
                    row["checksum"] = checksum_status(result, reference)
                table.append(row)
    return table


def markdown(session: Session, table: list[dict], expected: dict | None, boards: int) -> str:
    """The report: header, one table of the time and memory, the checksum differences, the operators."""
    clock = session.clock_hz / 1e6 if session.clock_hz else 64.0
    start = {"0": "off", "1": "on"}.get(session.cache_at_start, "unknown")
    summary = (
        f"Board `{session.board}`, CPU {clock:g} MHz, {session.runs} timed inferences per part, after the "
        "inferences of the checksums. Times are microseconds of `compute` only, from the DWT cycle counter. "
        "The board measured each part with the flash instruction cache off, then on. "
        f"The cache was {start} at the start of the program."
    )
    lines = [
        "# CNN parts on the board",
        "",
        summary,
        "",
        "| Width | Part | Cache | `.tflite` (B) | Arena used (B) | Arena capacity (B) | Mean (us) | Minimum (us) | Maximum (us) | Checksum |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in table:
        lines.append(
            f"| {row['width']} | `{row['part']}` | {row['cache']} | {row.get('tflite_bytes', '')} "
            f"| {row.get('arena_used', '')} | {row.get('arena_capacity', '')} | {row.get('us_mean', '')} "
            f"| {row.get('us_min', '')} | {row.get('us_max', '')} | {row['checksum']} |"
        )
    estimate = (
        f"A tap needs one audio encoder run and one IMU encoder run for each of the {boards} boards, and one head run. "
        "The time below assumes that one board runs all of them one after the other (mean times)."
    )
    lines += ["", "## One tap on one board", ""]
    lines += [
        estimate,
        "",
        "| Width | Cache | Audio encoders (us) | IMU encoders (us) | Head (us) | Total (us) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for width in WIDTHS:
        for cache in CACHES:
            by_name = {row["part"]: row for row in table if row["width"] == width and row["cache"] == cache}
            try:
                audio = float(by_name["audio_encoder"]["us_mean"]) * boards
                imu = float(by_name["imu_encoder"]["us_mean"]) * boards
                head = float(by_name["head"]["us_mean"])
            except (KeyError, ValueError):
                lines.append(f"| {width} | {cache} | | | | |")
                continue
            lines.append(f"| {width} | {cache} | {audio:.0f} | {imu:.0f} | {head:.0f} | {audio + imu + head:.0f} |")
    problems = []
    for width in WIDTHS:
        for name in PARTS:
            for cache in CACHES:
                where = f"width {width}, `{name}`, cache {cache}"
                result = session.results.get(result_key(width, name, cache))
                if result is None:
                    problems.append(f"- {where}: the board printed nothing.")
                    continue
                if result.error is not None:
                    problems.append(f"- {where}: {result.error}")
                    continue
                reference = expected["parts"].get(key(width, name)) if expected else None
                status = checksum_status(result, reference)
                if status == "unstable":
                    problems.append(f"- {where}: the output changed between two inferences.")
                elif status == "nanoglia-pc":
                    problems.append(
                        f"- {where}: the output equals the nanoglia output on the PC, "
                        "not the LiteRT output. The two runtimes differ on this part by a rounding step."
                    )
                elif status == "MISMATCH":
                    problems.append(
                        f"- {where}: the checksums {result.fields.get('fnv1a')} differ from the "
                        f"expected {','.join(reference['fnv1a'])} "
                        f"({first_difference(result.fields.get('hex', ''), reference['hex'])})."
                    )
    lines += ["", "## Checks", ""]
    lines += problems if problems else ["All checksums equal the LiteRT reference. All inferences were stable."]
    lines += ["", "## Operators", "", f"Cycles of each operator in one extra run ({clock:g} cycles are 1 us).", ""]
    for width in WIDTHS:
        for name in PARTS:
            for cache in CACHES:
                result = session.results.get(result_key(width, name, cache))
                if result is None or not result.operators:
                    continue
                lines += [
                    f"Width {width}, `{name}`, cache {cache}:",
                    "",
                    "| Operator | Kernel | Cycles | Microseconds |",
                    "|---:|---|---:|---:|",
                ]
                for index, kernel, cycles in sorted(result.operators):
                    lines.append(f"| {index} | `{kernel}` | {cycles} | {cycles / clock:.1f} |")
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_csv(path: Path, table: list[dict], session: Session) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["board", *COLUMNS])
        writer.writeheader()
        for row in table:
            writer.writerow({"board": session.board, **row})


def find_port(wait: float, requested: str | None, board: str | None = None) -> str:
    """Return the port of the board that runs the benchmark firmware, waiting for it to enumerate.

    `board` is the chip identifier of the board, or a part of it, as in `scripts/flash.sh`.
    """
    deadline = time.monotonic() + wait
    if requested:
        # After the flash, the board reboots and its port does not exist for a moment.
        while not Path(requested).exists():
            if time.monotonic() >= deadline:
                raise SystemExit(f"The port {requested} does not exist within {wait:g} s. Is the board plugged in?")
            time.sleep(0.25)
        return requested
    from serial.tools import list_ports

    while True:
        ports = [
            port
            for port in list_ports.comports()
            if port.vid == USB_VENDOR
            and port.pid == USB_PRODUCT
            and (port.product or "") == PRODUCT
            and (not board or board.lower() in (port.serial_number or "").lower())
        ]
        if len(ports) == 1:
            return ports[0].device
        if len(ports) > 1:
            names = ", ".join(f"{port.device} ({port.serial_number})" for port in ports)
            raise SystemExit(f"Several boards run the benchmark: {names}. Choose one with --board or --port.")
        if time.monotonic() >= deadline:
            raise SystemExit(
                f"No board with the product name '{PRODUCT}' within {wait:g} s. Flash it first "
                "(`mise run benchmark`), or choose the board with --board."
            )
        time.sleep(0.25)


def read_session(
    port: str,
    timeout: float,
    echo: bool,
    silence: float = 5.0,
    attempts: int = 3,
    log: TextIO | None = None,
) -> tuple[Session, str]:
    """Open the port (this sets DTR and starts the pass) and read until the `end` line or the timeout.

    The board starts a pass when DTR rises. If another program already holds the port open (for example
    ModemManager, which probes a new serial port for a few seconds), DTR does not rise when this script
    opens it. After `silence` seconds without any byte, or after a pass that this script joined in the
    middle, the script lowers DTR for 0.5 s and raises it again, so that the board starts a new pass.

    Each line goes to `log` (flushed) as soon as it arrives, so an interruption or an error keeps it.
    A line that the parser cannot read is kept in the log and skipped.
    """
    import serial

    deadline = time.monotonic() + timeout
    session, text = Session(), []
    with serial.Serial(port, 115200, timeout=0.5) as handle:
        for attempt in range(attempts):
            session, text, buffer, received = Session(), [], b"", False
            handle.reset_input_buffer()
            last = time.monotonic()
            while time.monotonic() < deadline and not session.finished:
                chunk = handle.read(256)
                if not chunk:
                    if not received and time.monotonic() - last > silence:
                        break
                    continue
                received = True
                buffer += chunk
                while b"\n" in buffer:
                    raw, buffer = buffer.split(b"\n", 1)
                    line = raw.decode("ascii", errors="replace").strip()
                    text.append(line)
                    if log is not None:
                        log.write(line + "\n")
                        log.flush()
                    if echo:
                        print(line, flush=True)
                    try:
                        parse_line(session, line)
                    except ValueError:
                        print(f"warning: unreadable line: {line[:80]!r}", file=sys.stderr)
            if session.board and session.finished:
                break
            if attempt + 1 < attempts and time.monotonic() < deadline:
                print("no complete pass: asking the board for a new one (DTR low, then high)", file=sys.stderr)
                if log is not None:
                    log.write("# DTR pulse: new pass requested\n")
                    log.flush()
                handle.dtr = False
                time.sleep(0.5)
                handle.dtr = True
    return session, "\n".join(text) + "\n"


def command_prepare(arguments: argparse.Namespace) -> int:
    binary = resolve_binary(arguments.binary)
    if binary is None:
        print(
            "warning: no nanoglia-check binary (build host/nanoglia-check or pass --binary): "
            "the expected file holds the LiteRT outputs only",
            file=sys.stderr,
        )
    scratch = arguments.work or Path.home() / ".cache" / "touchwood-scratch" / "board-benchmark" / "prepare"
    try:
        expected = prepare(arguments.models, binary, scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    arguments.expected.write_text(json.dumps(expected, indent=2) + "\n")
    for name, entry in expected["parts"].items():
        reference = entry.get("nanoglia_pc_fnv1a")
        if reference is None:
            agreement = "nanoglia on the PC not checked"
        elif reference == entry["fnv1a"]:
            agreement = "nanoglia on the PC equal"
        else:
            agreement = "nanoglia on the PC DIFFERENT"
        print(
            f"{name:22} {','.join(entry['fnv1a'])}  {agreement}  distinct output values {entry['distinct_output_values']}"
        )
    print(f"wrote {arguments.expected}")
    return 0


def command_run(arguments: argparse.Namespace) -> int:
    expected = json.loads(arguments.expected.read_text()) if arguments.expected.exists() else None
    if expected is None:
        print(f"warning: no {arguments.expected}: the checksums are not checked", file=sys.stderr)
    arguments.output.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    log_path = arguments.output / f"{stamp}.log"
    if arguments.input is not None:
        text = arguments.input.read_text()
        session = parse_text(text, warn=True)
    else:
        port = find_port(arguments.wait, arguments.port, arguments.board)
        print(f"reading {port}", file=sys.stderr)
        # The log grows line by line while the bytes arrive: Ctrl+C or an error keeps what was received.
        with log_path.open("w") as log:
            session, text = read_session(port, arguments.timeout, echo=arguments.echo, log=log)
    stem = f"{stamp}-{session.board or 'board'}"
    if arguments.input is None:
        log_path = log_path.rename(arguments.output / f"{stem}.log")
    else:
        log_path = arguments.output / f"{stem}.log"
        log_path.write_text(text)
    status = 0
    if not session.finished:
        print("error: the board did not print the end line: the results are incomplete", file=sys.stderr)
        status = 1
    if not session.results:
        print(f"The board printed no result. The log is {log_path}.", file=sys.stderr)
        return 2
    table = rows(session, expected)
    report = markdown(session, table, expected, arguments.boards)
    (arguments.output / f"{stem}.md").write_text(report)
    write_csv(arguments.output / f"{stem}.csv", table, session)
    print(report)
    print(f"wrote {arguments.output / stem}.md, .csv and .log", file=sys.stderr)
    failed = [row for row in table if row["checksum"] not in ("ok", "no-reference")]
    return 1 if failed else status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare_parser = commands.add_parser("prepare", help="compute the expected checksums (PC, before the session)")
    prepare_parser.add_argument("--models", type=Path, default=MODELS, help="directory with width-1 and width-2")
    prepare_parser.add_argument("--expected", type=Path, default=EXPECTED, help="file to write")
    prepare_parser.add_argument("--binary", type=Path, default=None, help="nanoglia-check binary")
    prepare_parser.add_argument("--work", type=Path, default=None, help="scratch directory")
    prepare_parser.set_defaults(handler=command_prepare)

    run_parser = commands.add_parser("run", help="read the board and write the report (lab)")
    run_parser.add_argument(
        "--port",
        default=os.environ.get("PORT") or None,
        help="serial port (default: the environment variable PORT). Prefer --board: the port number changes after a flash",
    )
    run_parser.add_argument(
        "--board",
        default=os.environ.get("BOARD") or None,
        help="chip identifier of the board, or a part of it (default: the environment variable BOARD)",
    )
    run_parser.add_argument("--wait", type=float, default=20.0, help="seconds to wait for the board to enumerate")
    run_parser.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for the end line")
    run_parser.add_argument("--expected", type=Path, default=EXPECTED, help="expected checksums")
    run_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="directory of the report files")
    run_parser.add_argument("--boards", type=int, default=3, help="boards in the tap time estimate")
    run_parser.add_argument("--echo", action="store_true", help="print each line of the board as it arrives")
    run_parser.add_argument("--input", type=Path, default=None, help="parse a saved log instead of reading the port")
    run_parser.set_defaults(handler=command_run)

    arguments = parser.parse_args(argv)
    return arguments.handler(arguments)


if __name__ == "__main__":
    sys.exit(main())
