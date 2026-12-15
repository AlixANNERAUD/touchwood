"""Guided dataset recording from one or more boards running the `acquisition` firmware.

Full procedure: host/DATASET.md. Typical session with three boards and a grid of tap points:

    uv run python scripts/record.py --session 20261210_table1_s1 \\
        --ports A=/dev/serial/by-id/...,B=...,C=... --points 16x8 --taps 10 --condition finger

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
import os
import random
import signal
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import serial

from touchwood.protocol import TYPE_INFO, Decoder, encode
from touchwood.recording import Take, consume_frame, lock_is_live, write_journal_header, write_journal_record
from touchwood.sync import ALIGN_TOLERANCE_MS, align, fit_clock, usable
from touchwood.taps import GUIDED_POINT_LABEL, detect_guided_onsets, detect_onsets, match_onsets

FS = 16_000
SYNC_JITTER_WARN_US = 50.0  # a fast spread of the SOF times above this is not a USB host controller clock
GUIDED_STOP_WAIT_S = 1.0  # Leave time after the last requested tap for all boards to capture it.
DATA = Path(__file__).resolve().parents[1] / "data" / "raw"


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
        self.error: Exception | None = None
        self.journal = None
        self.journal_path: Path | None = None
        self._journal_sync = 0.0
        self._live_onsets = np.empty(0, dtype=int)
        self._live_processed = 0

    def run(self) -> None:
        try:
            while self.alive:
                # Read what has arrived (at least 1 byte): a large read would wait for the timeout and blur the arrival time.
                data = self.serial.read(self.serial.in_waiting or 1)
                with self.lock:
                    # One host clock for all boards (threads of one process): used to align the board clocks offline.
                    arrival_ns = time.monotonic_ns()
                    arrival = arrival_ns / 1e9
                    for frame in self.decoder.feed(data):
                        # The decoder checks the payload length of each type, so the parsing below cannot fail.
                        if frame.kind == TYPE_INFO:
                            self.info = frame.text()
                            continue
                        if not self.recording:
                            continue
                        if self.journal is not None:
                            write_journal_record(
                                self.journal, encode(frame.kind, frame.seq, frame.payload, frame.flags), arrival_ns
                            )
                            now = time.monotonic()
                            if now - self._journal_sync >= 0.25:
                                self.journal.flush()
                                os.fsync(self.journal.fileno())
                                self._journal_sync = now
                        consume_frame(self.take, frame, arrival)
        except Exception as exc:  # noqa: BLE001 - a reader thread must report every failure.
            self.error = exc
            self.alive = False

    def start_take(self) -> None:
        self.start_take_with_journal(None)

    def start_take_with_journal(self, path: Path | None) -> None:
        with self.lock:
            if not self.alive:
                raise RuntimeError(f"board {self.name} reader is not running")
            take = Take(t0=time.time())
            self._live_onsets = np.empty(0, dtype=int)
            self._live_processed = 0
            self.journal_path = None  # set only when the lock is ours, so that close() never removes another lock
            if path is not None:
                lock_path = path.with_name(path.name + ".lock")
                if lock_path.exists():
                    if lock_is_live(lock_path):
                        raise RuntimeError(f"journal is already locked: {path}")
                    lock_path.unlink()
                lock_path.write_text(f"{os.getpid()}\n")
                self.journal_path = path
            try:
                self.journal = path.open("wb") if path else None
                if self.journal is not None:
                    write_journal_header(self.journal, self.name, self.info, take.t0)
                    self.journal.flush()
                    os.fsync(self.journal.fileno())
            except Exception:
                if self.journal is not None:
                    self.journal.close()
                    self.journal = None
                if path is not None:
                    path.with_name(path.name + ".lock").unlink(missing_ok=True)
                raise
            self.take = take
            self.recording = True

    def stop_take(self) -> Take:
        with self.lock:
            self.recording = False
            if self.journal is not None:
                try:
                    self.journal.flush()
                    os.fsync(self.journal.fileno())
                except Exception as exc:  # noqa: BLE001 - preserve the take after storage errors.
                    self.error = exc
                finally:
                    try:
                        self.journal.close()
                    finally:
                        self.journal = None
            return self.take.finish()

    def live_taps(self, guided: bool = False) -> int:
        with self.lock:
            blocks = list(self.take.audio)
            use_guided_detector = guided and len(self.take.sync_seq) > 0
        audio = np.concatenate(blocks) if blocks else np.empty(0, np.int16)
        if use_guided_detector:
            return len(detect_guided_onsets(audio, FS))
        if len(audio) <= self._live_processed:
            return len(self._live_onsets)
        if self._live_processed < FS // 2 and len(audio) > FS // 2:
            self._live_onsets = detect_onsets(audio, FS)
            self._live_processed = len(audio)
            return len(self._live_onsets)
        start = max(0, self._live_processed - FS)
        recent = detect_onsets(audio[start:], FS) + start
        new = recent[recent >= self._live_processed]
        self._live_onsets = np.concatenate((self._live_onsets, new))
        self._live_processed = len(audio)
        return len(self._live_onsets)

    def close(self) -> None:
        self.alive = False
        if self.is_alive():
            self.join(timeout=1)
        if self.journal is not None:
            try:
                self.journal.close()
            except Exception as exc:  # noqa: BLE001 - cleanup must continue after close errors.
                self.error = exc
            finally:
                self.journal = None
        if self.journal_path is not None:
            self.journal_path.with_name(self.journal_path.name + ".lock").unlink(missing_ok=True)
        self.serial.close()


def parse_ports(spec: str) -> dict[str, str]:
    """'A=/dev/ttyACM0,B=/dev/ttyACM1' -> {'A': ..., 'B': ...}."""
    return dict(item.split("=", 1) for item in spec.split(","))


def release_journal(path: Path) -> None:
    """Remove a journal and its process lock after an aborted take."""
    path.unlink(missing_ok=True)
    path.with_name(path.name + ".lock").unlink(missing_ok=True)


def imu_expected(info: str) -> bool:
    """True if the info frame announces an IMU stream (`imu_fs` > 0)."""
    fields = dict(item.split("=", 1) for item in info.split("; ") if "=" in item)
    return int(fields.get("imu_fs", "0")) > 0


def check_take(
    takes: dict[str, Take], readers: dict, target: int | None, *, guided_point: bool = False
) -> tuple[dict, list[str]]:
    """Quality report of one take. Returns (stats for takes.csv, list of warnings)."""
    stats, warnings, onsets = {}, [], {}
    guided = guided_point and all(len(take.sync_seq) for take in takes.values())
    detector = detect_guided_onsets if guided else detect_onsets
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
        onsets[b] = detector(audio, FS)
        stats[f"taps_{b}"], stats[f"dropped_{b}"] = len(onsets[b]), dropped
        if len(audio) == 0:
            warnings.append(f"board {b}: no audio received (firmware? cable?)")
        if dropped:
            warnings.append(f"board {b}: {dropped} dropped blocks (USB too slow, close other apps)")
        if clipped > 1e-4:
            warnings.append(f"board {b}: clipping on {clipped:.2%} of samples (tap softer)")
        count = len(onsets[b])
        if target == 2:
            # One double tap: any other count makes the take unpaired, whatever the detector.
            unexpected = count != 2
        elif target and guided:
            unexpected = not target <= count <= target + 1
        else:
            unexpected = bool(target) and abs(count - target) > max(2, target // 10)
        if unexpected:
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
        if clock.usb_jitter_us > SYNC_JITTER_WARN_US:
            warnings.append(
                f"board {b}: SOF times jitter by {clock.usb_jitter_us:.0f} us (check the USB path: hub, second controller)"
            )
        elif clock.reliable:
            clocks[b] = clock
    if len(clocks) >= 2:
        warnings.extend(f"{reason} (limit {ALIGN_TOLERANCE_MS:.0f} ms)" for reason in usable(clocks, align(clocks)))
    if len(onsets) >= 2:
        stats["paired"] = len(next(iter(match_onsets(onsets, FS).values())))
        if stats["paired"] < 0.9 * max(len(o) for o in onsets.values()):
            warnings.append(f"only {stats['paired']} taps heard by all boards (one board not hearing the taps?)")
    return stats, warnings


def save_take(
    session_dir: Path,
    label: str,
    takes: dict[str, Take],
    readers: dict,
    stats: dict,
    args,
    stamp: str | None = None,
    notes: str | None = None,
    journals: dict[str, Path] | None = None,
    force: bool = False,
) -> str:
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
    imu_frame_overrun    (frames,)      True when the IMU FIFO discarded samples before this frame
    sync_seq             (points,)      sequence number of the audio block of each sync frame (the SOF synchronisation,
                                        see touchwood/sync.py; empty or absent with an old firmware)
    sync_block           (points,)      hardware block index of the same block: it counts every end of a microphone
                                        buffer, so it is ahead of sync_seq after an overrun (absent in older files)
    sync_end_ticks       (points,)      uint32, ticks of the 16 MHz board timer when the microphone finished that block
    sync_frame           (points,)      uint16, USB frame number (11 bits) of the latest start-of-frame packet
    sync_sof_ticks       (points,)      uint32, ticks of the same timer when that packet arrived
    fs, info, t0                        audio rate, info frame of the board, wall-clock time (time.time) when the take started
    """
    stamp = stamp or datetime.now().strftime("%H%M%S")
    output_paths = {b: session_dir / f"{b}_{label}_{stamp}.npz" for b in takes}
    if not force:
        existing = [path for path in output_paths.values() if path.exists()]
        if existing:
            raise FileExistsError(f"take output already exists: {existing[0]}")
    log = session_dir / "takes.csv"
    fieldnames, existing_rows = read_takes_log(log)  # check takes.csv before any .npz is written
    for b, take in takes.items():
        output = output_paths[b]
        temporary = output.with_name(f".{output.name}.tmp")
        try:
            write_npz(temporary, take, readers[b].info)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        os.replace(temporary, output)
    _sync_directory(session_dir)
    _write_takes_row(session_dir, log, fieldnames, existing_rows, stamp, label, takes, stats, args, notes)
    if journals:
        for path in journals.values():
            release_journal(path)
    return stamp


def write_npz(path: Path, take: Take, info: str) -> None:
    """Write one board's take to `path` and fsync it."""
    with path.open("wb") as file:
        np.savez_compressed(
            file,
            audio=take.audio,
            seq=take.seq,
            audio_timestamp=take.audio_timestamp,
            audio_host_time=take.audio_host_time,
            imu=take.imu,
            imu_frame_seq=take.imu_frame_seq,
            imu_frame_len=take.imu_frame_len,
            imu_frame_timestamp=take.imu_frame_timestamp,
            imu_frame_overrun=take.imu_frame_overrun,
            sync_seq=take.sync_seq,
            sync_block=take.sync_block,
            sync_end_ticks=take.sync_end_ticks,
            sync_frame=take.sync_frame,
            sync_sof_ticks=take.sync_sof_ticks,
            fs=FS,
            info=info,
            t0=np.nan if take.t0 is None else take.t0,
        )
        file.flush()
        os.fsync(file.fileno())


def read_takes_log(log: Path) -> tuple[list[str], list[dict]]:
    """Column names and rows of `takes.csv` (empty when the file is missing or empty).

    Raises ValueError when a row has more fields than the header: the file is damaged, and the take
    must not be written before it is repaired.
    """
    if not log.exists() or log.stat().st_size == 0:
        return [], []
    with log.open(newline="") as existing_file:
        fieldnames = next(csv.reader(existing_file), [])
        existing_file.seek(0)
        rows = list(csv.DictReader(existing_file))
    for number, item in enumerate(rows, start=2):
        if None in item:
            raise ValueError(f"{log}: line {number} has more fields than the header; repair the file first")
    return fieldnames, rows


def _write_takes_row(session_dir, log, fieldnames, existing_rows, stamp, label, takes, stats, args, notes) -> None:
    """Add the row of one take to `takes.csv` (once), with the union of the columns, atomically."""
    row = {
        "stamp": stamp,
        "label": label,
        "condition": args.condition,
        "operator": args.operator,
        "boards": "+".join(takes),
        "seconds": round(max(len(t.audio) for t in takes.values()) / FS, 1),
        **stats,
        "notes": args.notes if notes is None else notes,
    }
    fieldnames = list(fieldnames)
    for key in row:
        if key not in fieldnames:
            fieldnames.append(key)
    if not any(item.get("stamp") == stamp and item.get("label") == label for item in existing_rows):
        existing_rows = [*existing_rows, row]
    temporary_log = log.with_name(f".{log.name}.tmp")
    try:
        with temporary_log.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(existing_rows)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_log, log)
    except BaseException:
        temporary_log.unlink(missing_ok=True)
        raise
    _sync_directory(session_dir)


def _sync_directory(path: Path) -> None:
    """Flush directory metadata after an atomic rename."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def record_one(
    label: str, readers: dict, args, prompt: bool, session_dir: Path
) -> tuple[dict[str, Take], bool, str, dict[str, Path], str]:
    """Record one take on all boards. Stops after --seconds, or once --taps taps are heard."""
    if prompt:
        if args.taps == 2:
            input(f"\n▶ {label}: press Enter, then tap one natural double tap (0.3 to 0.5 s apart)... ")
        else:
            input(f"\n▶ {label}: press Enter, then tap {args.taps} times (≈1 per second, irregular)... ")
    stamp = datetime.now().strftime("%H%M%S")
    journals = {b: session_dir / f"{b}_{label}_{stamp}.partial" for b in readers}
    for b, r in readers.items():
        try:
            r.start_take_with_journal(journals[b])
        except Exception:
            for started, started_reader in readers.items():
                if started_reader is r:
                    break
                try:
                    started_reader.stop_take()
                finally:
                    release_journal(journals[started])
            raise
    t_end = time.monotonic() + args.seconds
    first = next(iter(readers.values()))
    guided_point = prompt and GUIDED_POINT_LABEL.fullmatch(label) is not None
    interrupted = False
    take_note = ""
    try:
        while time.monotonic() < t_end:
            time.sleep(0.25)
            errors = [(b, r.error) for b, r in readers.items() if r.error is not None]
            if errors:
                print(f"\n  WARNING board {errors[0][0]} disconnected: {errors[0][1]}")
                take_note = f"board {errors[0][0]} disconnected"
                break
            n = first.live_taps(guided=guided_point)
            print(f"\r  recording {label}: {n} taps, {t_end - time.monotonic():4.1f} s left ", end="", flush=True)
            if prompt and args.taps and n >= args.taps:
                time.sleep(GUIDED_STOP_WAIT_S)
                break
    except KeyboardInterrupt:
        interrupted = True
    print()
    if interrupted:
        take_note = (take_note + "; " if take_note else "") + "interrupted"
    takes = {}
    for b, reader in readers.items():
        try:
            takes[b] = reader.stop_take()
        except Exception as exc:  # noqa: BLE001 - finish every board after a stop failure.
            reader.error = exc
            reader.recording = False
            takes[b] = reader.take.finish()
        if reader.error is not None and f"board {b}" not in take_note:
            warning = f"board {b}: {reader.error}"
            print(f"  WARNING {warning}")
            take_note = (take_note + "; " if take_note else "") + warning
    return takes, interrupted, stamp, journals, take_note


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

    def stop_signal(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop_signal)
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
                dead = [b for b, reader in readers.items() if not reader.alive]
                if dead:
                    raise RuntimeError(f"board reader stopped: {', '.join(dead)}")
                takes, interrupted, stamp, journals, take_note = record_one(
                    label, readers, args, prompt=guided, session_dir=session_dir
                )
                stats, warnings = check_take(takes, readers, args.taps if guided else None, guided_point=bool(grid))
                print("  " + ", ".join(f"{k}={v}" for k, v in stats.items()))
                for w in warnings:
                    print("  ⚠", w)
                answer = input("  [k]eep / [r]edo / [s]kip? ").strip().lower() if guided else "k"
                if answer.startswith("r"):
                    for path in journals.values():
                        path.unlink(missing_ok=True)
                        path.with_name(path.name + ".lock").unlink(missing_ok=True)
                    continue
                if not answer.startswith("s"):
                    notes = "; ".join(item for item in (args.notes, take_note) if item)
                    stamp = save_take(
                        session_dir, label, takes, readers, stats, args, stamp=stamp, notes=notes, journals=journals
                    )
                    print(f"  saved {label}_{stamp} -> {session_dir}")
                else:
                    for path in journals.values():
                        path.unlink(missing_ok=True)
                        path.with_name(path.name + ".lock").unlink(missing_ok=True)
                if interrupted and guided:
                    try:
                        if not input("  continue with the next label? [y/N] ").strip().lower().startswith("y"):
                            return
                    except KeyboardInterrupt:
                        return
                break
    finally:
        for r in readers.values():
            r.close()


if __name__ == "__main__":
    main()
