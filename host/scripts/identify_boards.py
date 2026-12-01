"""Find which physical board has which chip identifier: tap on top of one board, the loudest board is that one.

    uv run python scripts/identify_boards.py [--seconds 6]

The script opens every touchwood acquisition board in /dev/serial/by-id/ at the same time, records for a
few seconds, and prints the peak and the root mean square (RMS) of the microphone of each board. Tap hard
3 times on the table right above one board during the recording. The board with the highest peak is the
board under the taps. Repeat for each board. Do not run it during a recording: a port can be open in only
one program.
"""

import argparse
import glob
import threading
import time

import numpy as np
import serial

from touchwood.protocol import TYPE_AUDIO, Decoder

PATTERN = "/dev/serial/by-id/usb-touchwood_touchwood_acquisition_*-if00"


def read_audio(port: str, seconds: float, out: dict) -> None:
    blocks = []
    with serial.Serial(port, baudrate=115200, timeout=0.05) as s:
        decoder = Decoder()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            for frame in decoder.feed(s.read(s.in_waiting or 1)):
                if frame.kind == TYPE_AUDIO:
                    blocks.append(frame.audio())
    out[port] = np.concatenate(blocks).astype(np.float64) if blocks else np.empty(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=6.0, help="recording time (default 6 s)")
    args = ap.parse_args()
    ports = sorted(glob.glob(PATTERN))
    if not ports:
        raise SystemExit("no touchwood acquisition board found in /dev/serial/by-id/")
    print(f"{len(ports)} boards. Tap hard 3 times right above ONE board, now ({args.seconds:.0f} s).")
    audio: dict[str, np.ndarray] = {}
    threads = [threading.Thread(target=read_audio, args=(p, args.seconds, audio)) for p in ports]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = []
    for p in ports:
        a = audio.get(p, np.empty(0))
        chip = p.split("_acquisition_")[1].removesuffix("-if00")
        a = a[1600:] if len(a) > 1600 else a  # skip the first 0.1 s (port opening)
        peak = float(np.max(np.abs(a - np.median(a)))) if len(a) else 0.0
        rms = float(np.sqrt(np.mean((a - np.mean(a)) ** 2))) if len(a) else 0.0
        rows.append((peak, chip, rms, len(a)))
    rows.sort(reverse=True)
    for i, (peak, chip, rms, n) in enumerate(rows):
        mark = "  <- loudest: the board under the taps" if i == 0 and peak > 0 else ""
        print(f"  {chip}  peak {peak:7.0f}  rms {rms:6.0f}  samples {n}{mark}")
    if len(rows) > 1 and rows[1][0] > 0 and rows[0][0] < 1.5 * rows[1][0]:
        print("  The two loudest boards are close: tap harder, right above the board, and run again.")


if __name__ == "__main__":
    main()
