"""Check the USB start-of-frame synchronisation of a take recorded by two or more boards.

    uv run python scripts/sync_check.py data/raw/<session>/A_<label>_<stamp>.npz data/raw/<session>/B_<label>_<stamp>.npz
    uv run python scripts/sync_check.py --session <session> --take <label>_<stamp>

It prints, for each board, how well the sync frames fit their lines (residuals in microseconds), and
the rate of the audio clock against the board timer (near zero: both come from the same crystal) and of the
board timer against the host frame clock (tens of parts per million). The SOF residuals (`usb rms us`) reached
92 microseconds in a take of 15 minutes measured on 8 December 2026: the host frame clock drifts slowly, the same for all boards, and the drift
cancels in the time differences. `usb jitter us` is the fast part of the residuals. It must stay at a few microseconds.
Then, for the taps that all boards heard, it prints
the difference between the times at which two boards received each tap, for each pair of boards.

Validation (physical): put two boards side by side, touching each other, and tap on the table at an
equal distance from both, for example on the line between them, 20 taps with a pause of one second.
The difference of each tap must be close to zero (a few tens of microseconds, from the position
of the tap and the microphones) and stable: a standard deviation below 30 microseconds. A bias that
changes from one take to the next, or a standard deviation of a millisecond or more, means that the
synchronisation does not work. Move one tap point toward one board: the difference must change by
the extra path divided by the speed of the wave.

The difference is the delay of the waveform between the two recordings, measured by cross-correlation
of a 32 ms window around each tap (the energy detector of `taps.py` only gives 2 ms steps), added to
the difference of the shared times of the two windows.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from touchwood.sync import ALIGN_TOLERANCE_MS, FS, align, delay_samples, fit_take, usable
from touchwood.taps import detect_onsets, match_onsets

DATA = Path(__file__).resolve().parents[1] / "data" / "raw"
PRE = 64  # samples before the onset in the correlation window
WINDOW = 512  # samples of the correlation window (32 ms)
MIN_PEAK = 0.5  # correlation below this: the two boards did not record the same waveform


def board_name(path: Path) -> str:
    return path.stem.split("_")[0]


def tap_delays(clocks: dict, audio: dict, onsets: dict, a: str, b: str, refine: bool) -> list[tuple[float, float]]:
    """(difference in microseconds, correlation peak) of each matched tap, for the boards a and b."""
    rows = []
    for oa, ob in zip(onsets[a], onsets[b]):
        lag, peak = 0.0, 1.0
        if refine:
            wa = audio[a][oa - PRE : oa - PRE + WINDOW]
            wb = audio[b][ob - PRE : ob - PRE + WINDOW]
            if len(wa) < WINDOW or len(wb) < WINDOW:
                continue
            lag, peak = delay_samples(wa, wb)
        difference = clocks[b].frames(ob + lag) - clocks[a].frames(oa)
        rows.append((float(difference) * 1000.0, peak))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="the .npz files of one take, one per board")
    ap.add_argument("--session", help="session folder name under data/raw (with --take)")
    ap.add_argument("--take", help="<label>_<stamp> of the take (with --session)")
    ap.add_argument(
        "--no-refine", action="store_true", help="use the onsets of the energy detector as they are (2 ms steps)"
    )
    args = ap.parse_args()
    files = list(args.files)
    if args.session and args.take:
        files += sorted((DATA / args.session).glob(f"*_{args.take}.npz"))
    if len(files) < 2:
        ap.error("give the files of two boards or more (or --session and --take)")

    data = {board_name(f): np.load(f) for f in files}
    audio = {b: d["audio"] for b, d in data.items()}
    clocks = {}
    print(
        "board  sync  rejected  audio/timer ppm  timer/host ppm  audio rms us  usb rms us  usb jitter us  usb error us"
    )
    for b, d in data.items():
        clock = fit_take(d)
        if clock is None:
            print(f"{b:5}  no usable sync frames: recorded without synchronisation")
            continue
        clocks[b] = clock
        error = clock.usb_jitter_us / np.sqrt(clock.sof_points)
        print(
            f"{b:5}  {clock.points:4}  {clock.rejected:8}  {clock.audio_ppm:+15.1f}  {clock.usb_ppm:+14.1f}"
            f"  {clock.audio_rms_us:12.2f}  {clock.usb_rms_us:10.2f}  {clock.usb_jitter_us:13.2f}  {error:12.3f}"
        )
        for warning in clock.warnings:
            print(f"       warning: {warning}")
    if len(clocks) < len(data):
        raise SystemExit("not every board has sync frames")
    residuals = align(clocks)
    for b, difference in residuals.items():
        print(
            f"board {b}: frame alignment against the host arrival time: {difference:+.1f} ms"
            f" (must be within {ALIGN_TOLERANCE_MS:.0f} ms)"
        )
    reasons = usable(clocks, residuals)
    if reasons:
        raise SystemExit("the shared time cannot be trusted:\n  " + "\n  ".join(reasons))

    onsets = {b: detect_onsets(x, FS) for b, x in audio.items()}
    matched = match_onsets(onsets, FS)
    taps = len(next(iter(matched.values())))
    print(f"\n{taps} taps heard by all boards")
    for a, b in combinations(clocks, 2):
        rows = tap_delays(clocks, audio, matched, a, b, refine=not args.no_refine)
        print(f"\nboards {a} -> {b}: time of {b} minus time of {a}, per tap")
        good = []
        for i, (difference, peak) in enumerate(rows):
            weak = peak < MIN_PEAK and not args.no_refine
            print(f"  tap {i:3}: {difference:+9.1f} us  correlation {peak:.2f}{'  (weak, ignored)' if weak else ''}")
            if not weak:
                good.append(difference)
        if good:
            values = np.asarray(good)
            print(
                f"  {len(values)} taps: mean {values.mean():+.1f} us, median {np.median(values):+.1f} us,"
                f" standard deviation {values.std():.1f} us"
            )


if __name__ == "__main__":
    main()
