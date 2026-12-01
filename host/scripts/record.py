"""Guided dataset recording from one or more boards running the `acquisition` firmware.

Full procedure: host/DATASET.md. Typical session with four boards and a grid of tap points:

    uv run python scripts/record.py --session 20261210_table1_s1 \\
        --ports A=/dev/serial/by-id/...,B=...,C=...,D=... --points 16x8 --taps 10 --condition finger

For each point (or each zone with --zones), in a random order, it asks you to tap, records all
boards at once, counts the taps, and checks the take (dropped blocks, clipping, agreement between
boards). You can keep or redo the take. Point labels are p<column>_<row>, from p00_00 (far left)
to p15_07 (near right) for --points 16x8. Single take, no prompt:

    uv run python scripts/record.py --session 20261110_desk1_s1 --label noise_speech --seconds 60

Output, one file per board and take, in data/raw/<session>/:
    <board>_<label>_<stamp>.npz   audio (int16) and IMU (int16, n x 6), see save_take() for the fields
    takes.csv                     one line per kept take (the session log)
    session.json                  setup metadata, written on the first run (see --surface, ...)
"""

import argparse
import csv
import json
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import serial

from touchwood.protocol import FLAG_OVERRUN, IMU_AXES, TYPE_AUDIO, TYPE_IMU, TYPE_INFO, TYPE_SYNC, Decoder
from touchwood.sync import ALIGN_TOLERANCE_MS, align, fit_clock, usable
from touchwood.taps import detect_onsets, match_onsets

FS = 16_000
SYNC_RMS_WARN_US = 50.0  # a spread of the SOF times above this is not a USB host controller clock
DATA = Path(__file__).resolve().parents[1] / "data" / "raw"


@dataclass
class Take:
    """Everything one board sent during one take. Per-frame lists until `finish()`."""

    audio: list = field(default_factory=list)
    seq: list = field(default_factory=list)
    audio_timestamp: list = field(default_factory=list)
    audio_host_time: list = field(default_factory=list)
    imu: list = field(default_factory=list)
    imu_frame_seq: list = field(default_factory=list)
    imu_frame_len: list = field(default_factory=list)
    imu_frame_timestamp: list = field(default_factory=list)
    imu_overruns: int = 0
    sync_seq: list = field(default_factory=list)
    sync_block: list = field(default_factory=list)
    sync_end_ticks: list = field(default_factory=list)
    sync_frame: list = field(default_factory=list)
    sync_sof_ticks: list = field(default_factory=list)
    t0: float | None = None

    def finish(self) -> "Take":
        """Lists of frames -> arrays."""
        self.audio = np.concatenate(self.audio) if self.audio else np.empty(0, np.int16)
        self.imu = np.concatenate(self.imu) if self.imu else np.empty((0, IMU_AXES), np.int16)
        for name in ("seq", "audio_timestamp", "imu_frame_seq", "imu_frame_len", "imu_frame_timestamp"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.uint32))
        self.audio_host_time = np.asarray(self.audio_host_time, dtype=np.float64)
        for name, dtype in (
            ("sync_seq", np.uint32),
            ("sync_block", np.uint32),
            ("sync_end_ticks", np.uint32),
            ("sync_frame", np.uint16),
            ("sync_sof_ticks", np.uint32),
        ):
            setattr(self, name, np.asarray(getattr(self, name), dtype=dtype))
        return self


class BoardReader(threading.Thread):
    """Reads one serial port in the background and keeps the audio and IMU frames of the current take."""

    def __init__(self, name: str, port: str):
        super().__init__(daemon=True)
        self.name, self.port = name, port
        self.serial = serial.Serial(port, baudrate=115200, timeout=0.05)  # baud is ignored by USB CDC
        self.decoder = Decoder()
        self.info = ""
        self.lock = threading.Lock()
        self.recording = False
        self.take = Take()
        self.alive = True

    def run(self) -> None:
        while self.alive:
            # Read what has arrived (at least 1 byte): a large read would wait for the timeout and blur the arrival time.
            data = self.serial.read(self.serial.in_waiting or 1)
            # One host clock for all boards (threads of one process): used to align the board clocks offline.
            arrival = time.monotonic()
            for frame in self.decoder.feed(data):
                # The decoder checks the payload length of each type, so the parsing below cannot fail.
                if frame.kind == TYPE_INFO:
                    self.info = frame.text()
                    continue
                with self.lock:
                    if not self.recording:
                        continue
                    take = self.take
                    if frame.kind == TYPE_AUDIO:
                        if take.t0 is None:
                            take.t0 = time.time()
                        take.audio.append(frame.audio())
                        take.seq.append(frame.seq)
                        take.audio_timestamp.append(frame.timestamp())
                        take.audio_host_time.append(arrival)
                    elif frame.kind == TYPE_IMU:
                        samples = frame.imu()
                        take.imu.append(samples)
                        take.imu_frame_seq.append(frame.seq)
                        take.imu_frame_len.append(len(samples))
                        take.imu_frame_timestamp.append(frame.timestamp())
                        take.imu_overruns += bool(frame.flags & FLAG_OVERRUN)
                    elif frame.kind == TYPE_SYNC:
                        block, end_ticks, usb_frame, sof_ticks = frame.sync()
                        take.sync_seq.append(frame.seq)
                        take.sync_block.append(block)
                        take.sync_end_ticks.append(end_ticks)
                        take.sync_frame.append(usb_frame)
                        take.sync_sof_ticks.append(sof_ticks)

    def start_take(self) -> None:
        with self.lock:
            self.take = Take()
            self.recording = True

    def stop_take(self) -> Take:
        with self.lock:
            self.recording = False
            return self.take.finish()

    def live_taps(self) -> int:
        with self.lock:
            blocks = list(self.take.audio)
        audio = np.concatenate(blocks) if blocks else np.empty(0, np.int16)
        return len(detect_onsets(audio, FS)) if len(audio) > FS // 2 else 0

    def close(self) -> None:
        self.alive = False
        self.join(timeout=1)
        self.serial.close()


def parse_ports(spec: str) -> dict[str, str]:
    """'A=/dev/ttyACM0,B=/dev/ttyACM1' -> {'A': ..., 'B': ...}."""
    return dict(item.split("=", 1) for item in spec.split(","))


def imu_expected(info: str) -> bool:
    """True if the info frame announces an IMU stream (`imu_fs` > 0)."""
    fields = dict(item.split("=", 1) for item in info.split("; ") if "=" in item)
    return int(fields.get("imu_fs", "0")) > 0


def check_take(takes: dict[str, Take], readers: dict, target: int | None) -> tuple[dict, list[str]]:
    """Quality report of one take. Returns (stats for takes.csv, list of warnings)."""
    stats, warnings, onsets = {}, [], {}
    for b, take in takes.items():
        audio, seq = take.audio, take.seq
        dropped = int(np.sum(np.diff(seq.astype(np.int64)) - 1)) if len(seq) > 1 else 0
        # IMU frames carry the index of their first sample: a gap means frames were dropped.
        imu_end = take.imu_frame_seq.astype(np.int64) + take.imu_frame_len
        imu_dropped = int(np.sum(take.imu_frame_seq[1:].astype(np.int64) - imu_end[:-1])) if len(imu_end) > 1 else 0
        stats[f"imu_{b}"], stats[f"imu_dropped_{b}"] = len(take.imu), imu_dropped + take.imu_overruns
        if imu_expected(readers[b].info) and len(audio) > FS and len(take.imu) == 0:
            warnings.append(f"board {b}: no IMU data received")
        if imu_dropped:
            warnings.append(f"board {b}: {imu_dropped} IMU samples dropped (USB too slow)")
        if take.imu_overruns:
            warnings.append(f"board {b}: IMU FIFO overrun in {take.imu_overruns} frames (firmware too slow)")
        clipped = float(np.mean(np.abs(audio.astype(np.int32)) >= 32000)) if len(audio) else 0.0
        onsets[b] = detect_onsets(audio, FS)
        stats[f"taps_{b}"], stats[f"dropped_{b}"] = len(onsets[b]), dropped
        if len(audio) == 0:
            warnings.append(f"board {b}: no audio received (firmware? cable?)")
        if dropped:
            warnings.append(f"board {b}: {dropped} dropped blocks (USB too slow, close other apps)")
        if clipped > 1e-4:
            warnings.append(f"board {b}: clipping on {clipped:.2%} of samples (tap softer)")
        if target and abs(len(onsets[b]) - target) > max(2, target // 10):
            warnings.append(f"board {b}: {len(onsets[b])} taps detected, {target} expected (double taps? too soft?)")
    clocks = {}
    for b, take in takes.items():
        if len(take.audio) <= FS:
            continue
        if len(take.sync_seq) == 0:
            warnings.append(f"board {b}: no sync frames (old firmware? time differences use the host arrival time)")
            continue
        clock = fit_clock(
            take.seq,
            take.sync_seq,
            take.sync_end_ticks,
            take.sync_frame,
            take.sync_sof_ticks,
            take.audio_host_time,
            take.sync_block,
        )
        if clock is None:
            warnings.append(f"board {b}: too few usable sync frames ({len(take.sync_seq)})")
            continue
        warnings.extend(f"board {b}: {w}" for w in clock.warnings)
        if clock.usb_rms_us > SYNC_RMS_WARN_US:
            warnings.append(f"board {b}: SOF times spread by {clock.usb_rms_us:.0f} us (boards behind a hub?)")
        elif clock.reliable:
            clocks[b] = clock
    if len(clocks) >= 2:
        warnings.extend(f"{reason} (limit {ALIGN_TOLERANCE_MS:.0f} ms)" for reason in usable(clocks, align(clocks)))
    if len(onsets) >= 2:
        stats["paired"] = len(next(iter(match_onsets(onsets, FS).values())))
        if stats["paired"] < 0.9 * max(len(o) for o in onsets.values()):
            warnings.append(f"only {stats['paired']} taps heard by all boards (one board not hearing the taps?)")
    return stats, warnings


def save_take(session_dir: Path, label: str, takes: dict[str, Take], readers: dict, stats: dict, args) -> str:
    """Fields of the .npz file:

    audio                (n,) int16     microphone samples at `fs`
    seq                  (blocks,)      sequence number of each 256-sample audio block
    audio_timestamp      (blocks,)      board time (us) at the end of each audio block
    audio_host_time      (blocks,)      host time (s, time.monotonic, shared by all boards) when the read
                                        that delivered the last byte of the block returned; measured on 3
                                        boards: 0.2 ms residual around a line fitted over the take
    imu                  (m, 6) int16   accelerometer X, Y, Z, gyroscope X, Y, Z (raw LSB, scales in `info`)
    imu_frame_seq        (frames,)      index of the first IMU sample of each frame
    imu_frame_len        (frames,)      samples in each IMU frame
    imu_frame_timestamp  (frames,)      board time (us) when the IMU FIFO level was read, just before the frame's samples
    sync_seq             (points,)      sequence number of the audio block of each sync frame (the SOF synchronisation,
                                        see touchwood/sync.py; empty or absent with an old firmware)
    sync_block           (points,)      hardware block index of the same block: it counts every end of a microphone
                                        buffer, so it is ahead of sync_seq after an overrun (absent in older files)
    sync_end_ticks       (points,)      uint32, ticks of the 16 MHz board timer when the microphone finished that block
    sync_frame           (points,)      uint16, USB frame number (11 bits) of the latest start-of-frame packet
    sync_sof_ticks       (points,)      uint32, ticks of the same timer when that packet arrived
    fs, info, t0                        audio rate, info frame of the board, wall-clock time (time.time) of the first block
    """
    stamp = datetime.now().strftime("%H%M%S")
    for b, take in takes.items():
        np.savez_compressed(
            session_dir / f"{b}_{label}_{stamp}.npz",
            audio=take.audio,
            seq=take.seq,
            audio_timestamp=take.audio_timestamp,
            audio_host_time=take.audio_host_time,
            imu=take.imu,
            imu_frame_seq=take.imu_frame_seq,
            imu_frame_len=take.imu_frame_len,
            imu_frame_timestamp=take.imu_frame_timestamp,
            sync_seq=take.sync_seq,
            sync_block=take.sync_block,
            sync_end_ticks=take.sync_end_ticks,
            sync_frame=take.sync_frame,
            sync_sof_ticks=take.sync_sof_ticks,
            fs=FS,
            info=readers[b].info,
            t0=np.nan if take.t0 is None else take.t0,
        )
    log = session_dir / "takes.csv"
    row = {
        "stamp": stamp,
        "label": label,
        "condition": args.condition,
        "operator": args.operator,
        "boards": "+".join(takes),
        "seconds": round(max(len(t.audio) for t in takes.values()) / FS, 1),
        **stats,
        "notes": args.notes,
    }
    new = not log.exists()
    with log.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
    return stamp


def record_one(label: str, readers: dict, args, prompt: bool) -> dict:
    """Record one take on all boards. Stops after --seconds, or once --taps taps are heard."""
    if prompt:
        input(f"\n▶ {label}: press Enter, then tap {args.taps} times (≈1 per second, irregular)... ")
    for r in readers.values():
        r.start_take()
    t_end = time.monotonic() + args.seconds
    first = next(iter(readers.values()))
    while time.monotonic() < t_end:
        time.sleep(0.25)
        n = first.live_taps()
        print(f"\r  recording {label}: {n} taps, {t_end - time.monotonic():4.1f} s left ", end="", flush=True)
        if prompt and args.taps and n >= args.taps:
            time.sleep(1.0)  # let the last tap ring out
            break
    print()
    return {b: r.stop_take() for b, r in readers.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="<date>_<surface>_<setup>, e.g. 20261110_desk1_s1")
    ap.add_argument("--ports", default="A=/dev/ttyACM0", help="board=port pairs, e.g. A=/dev/ttyACM0,B=/dev/ttyACM1")
    ap.add_argument("--zones", type=int, help="guided mode: record zones z0..z<N-1> in a random order")
    ap.add_argument(
        "--points",
        help="guided mode: record the tap points of a COLUMNSxROWS grid (p<column>_<row>) in a random order",
    )
    ap.add_argument(
        "--step",
        type=int,
        default=1,
        help="with --points: keep every STEP-th column and row (labels keep their full-grid indices)",
    )
    ap.add_argument(
        "--offset",
        default="0,0",
        help="with --step: first column and row kept, COLUMN,ROW, each from 0 to STEP - 1 (for example 1,1 with --step 2)",
    )
    ap.add_argument("--label", help="single take with this label (z3, noise_speech, ...)")
    ap.add_argument("--taps", type=int, default=25, help="taps per take (guided mode stops when reached)")
    ap.add_argument("--seconds", type=float, default=45.0, help="maximum duration of a take")
    ap.add_argument("--condition", default="finger", help="tap condition: finger, knuckle, soft, objects, ...")
    ap.add_argument("--operator", default="", help="who is tapping")
    ap.add_argument("--notes", default="")
    ap.add_argument("--surface", default="", help="session.json: surface description (first run)")
    ap.add_argument("--layout", default="", help="session.json: table size, grid, board positions (first run)")
    args = ap.parse_args()
    if sum(bool(x) for x in (args.zones, args.points, args.label)) != 1:
        ap.error("give one of --zones or --points (guided) or --label (single take)")
    if (args.step != 1 or args.offset != "0,0") and not args.points:
        ap.error("--step and --offset work only with --points")
    guided = bool(args.zones or args.points)
    grid = None
    if args.points:
        try:
            grid = tuple(int(n) for n in args.points.lower().split("x"))
        except ValueError:
            grid = ()
        if len(grid) != 2 or not all(1 <= n <= 100 for n in grid):
            ap.error("--points needs COLUMNSxROWS, each from 1 to 100, for example 16x8")
        try:
            offset = tuple(int(n) for n in args.offset.split(","))
        except ValueError:
            offset = ()
        if args.step < 1:
            ap.error("--step must be 1 or more")
        if len(offset) != 2 or not all(0 <= o < args.step for o in offset):
            ap.error("--offset needs COLUMN,ROW, each from 0 to STEP - 1")

    session_dir = DATA / args.session
    session_dir.mkdir(parents=True, exist_ok=True)
    meta = session_dir / "session.json"
    if not meta.exists():
        info = {
            "session": args.session,
            "created": datetime.now().isoformat(timespec="seconds"),
            "surface": args.surface,
            "layout": args.layout,
            "ports": args.ports,
        }
        meta.write_text(json.dumps(info, indent=2) + "\n")

    readers = {b: BoardReader(b, p) for b, p in parse_ports(args.ports).items()}
    for r in readers.values():
        r.start()
    time.sleep(1.0)
    for b, r in readers.items():
        print(f"board {b} on {r.port}: {r.info or 'no info frame yet (reopen the port if this persists)'}")

    if grid:
        columns, rows = grid
        kept = [
            f"p{c:02d}_{r:02d}" for r in range(offset[1], rows, args.step) for c in range(offset[0], columns, args.step)
        ]
        labels = random.sample(kept, len(kept))
    elif args.zones:
        labels = random.sample([f"z{i}" for i in range(args.zones)], args.zones)
    else:
        labels = [args.label]
    if guided:
        print("order for this session:", " ".join(labels))
    try:
        for label in labels:
            while True:
                takes = record_one(label, readers, args, prompt=guided)
                stats, warnings = check_take(takes, readers, args.taps if guided else None)
                print("  " + ", ".join(f"{k}={v}" for k, v in stats.items()))
                for w in warnings:
                    print("  ⚠", w)
                answer = input("  [k]eep / [r]edo / [s]kip? ").strip().lower() if guided else "k"
                if answer.startswith("r"):
                    continue
                if not answer.startswith("s"):
                    stamp = save_take(session_dir, label, takes, readers, stats, args)
                    print(f"  saved {label}_{stamp} -> {session_dir}")
                break
    finally:
        for r in readers.values():
            r.close()


if __name__ == "__main__":
    main()
