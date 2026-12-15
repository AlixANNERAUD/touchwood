"""Copy the tap messages of the secondary board to the main board of the two-board firmware.

    uv run python scripts/pair_relay.py

The two boards run `firmware/inference` with the roles `pair-secondary` and `pair-main` (see
`firmware/README.md`). They have no link to each other. The secondary board prints one line `pair ...`
for each tap. This script copies each such line, byte for byte, to the serial port of the main board,
and prints the lines of the two boards. The main board matches the taps and computes the zone.

The script computes nothing: it does not decode a message, and it does not use the content of a line,
except its first word `pair`. With `--log FILE` it also writes every line to a file, with the time of
its arrival.

Without `--secondary` and `--main`, the script takes the only board of each role that is plugged in,
from the names in `/dev/serial/by-id/`. With several pairs, give the two ports.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

MESSAGE_PREFIX = b"pair "
BY_ID = Path("/dev/serial/by-id")


def find_port(role: str) -> str:
    """The serial port of the only board with this role, from its USB product name."""
    ports = sorted(BY_ID.glob(f"usb-touchwood_touchwood_pair_{role}_*-if00"))
    if len(ports) != 1:
        found = ", ".join(port.name for port in ports) or "none"
        raise SystemExit(f"expected one board with the role {role} in {BY_ID}, found: {found}. Give --{role}.")
    return str(ports[0])


def handle_line(name: str, line: bytes, main_port, write) -> bool:
    """Process one line of the board `name`. Returns True if the line went to the main board.

    A message line of the secondary board goes to the main board, unchanged, with one line end. Every
    line goes to `write` with the name of its board.
    """
    text = line.rstrip(b"\r\n")
    if not text:
        return False
    forward = name == "secondary" and text.startswith(MESSAGE_PREFIX)
    if forward:
        main_port.write(text + b"\n")
        main_port.flush()
    write(f"{name}: {text.decode('ascii', errors='replace')}")
    return forward


def read_lines(name: str, port, main_port, write, stop: threading.Event) -> None:
    """Read the lines of one board until `stop` is set or the port fails."""
    try:
        while not stop.is_set():
            line = port.readline()
            if line:
                handle_line(name, line, main_port, write)
    except Exception as error:  # noqa: BLE001 - a board that is unplugged ends the relay with a message
        write(f"{name}: port error: {error}")
        stop.set()


def main(argv: list[str] | None = None) -> int:
    import serial

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--secondary", help="serial port of the secondary board (default: found by its name)")
    parser.add_argument("--main", help="serial port of the main board (default: found by its name)")
    parser.add_argument("--log", type=Path, help="also write the lines to this file")
    arguments = parser.parse_args(argv)

    ports = {
        "secondary": serial.Serial(arguments.secondary or find_port("secondary"), 115200, timeout=0.2),
        "main": serial.Serial(arguments.main or find_port("main"), 115200, timeout=0.2),
    }
    log = arguments.log.open("a") if arguments.log else None
    lock = threading.Lock()
    start = time.monotonic()

    def write(text: str) -> None:
        with lock:
            print(text, flush=True)
            if log:
                log.write(f"{time.monotonic() - start:9.3f} {text}\n")
                log.flush()

    stop = threading.Event()
    threads = [
        threading.Thread(target=read_lines, args=(name, port, ports["main"], write, stop), daemon=True)
        for name, port in ports.items()
    ]
    for thread in threads:
        thread.start()
    try:
        while not stop.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        stop.set()
    for thread in threads:
        thread.join(timeout=1.0)
    for port in ports.values():
        port.close()
    if log:
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
