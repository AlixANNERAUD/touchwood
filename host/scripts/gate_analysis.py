"""Measure the false triggers of the energy tap detector and simulate a microphone + IMU gate.

The detector is `touchwood.taps.detect_onsets`, which `scripts/record.py` also uses to count taps
during the recording. This script runs it on each continuous take that has a labels CSV, and matches
its detections to the labelled taps, one to one, within 30 ms.

    uv run python scripts/gate_analysis.py --output <directory> [--data data/raw] [--include-noise]
        [--imu-reference floor|labeller]

It writes to `--output`:

- `gating_tables.md`: detection counts compared with the live counts of `takes.csv`, labelled taps
  compared with the taps of the protocol, causes of the missed taps, gate sweeps, and thresholds that
  are chosen on one session and evaluated on the other sessions;
- `missed_taps.csv`: one row per missed tap and board;
- `detections.csv`: one row per detection and board.

Levels:

- Microphone: peak of the 300 Hz high-pass energy in the first 20 ms, in dB above the median of the
  same take. In a noise take, the median is the median of that noise take.
- IMU: peak accelerometer deviation in [-5, +40] ms, in dB above a noise reference.
  `--imu-reference floor` (default): the median of the RMS values of the 100 ms segments in the 2 s
  before the event. `--imu-reference labeller`: the RMS in [-300, -50] ms, as
  `scripts/label_sequence.py` computes it. This window can contain the response to the previous tap.
  Thus a detection shortly after a tap gets a low level. A device can compute both IMU references.
  A device cannot compute the microphone reference while it records, because it is the median of the
  whole take.

Limits: the labeller accepts a tap only if its microphone level reaches 25, 35 or 40 dB, with the
same level as this script, and, for some taps, if the IMU level reaches 12 dB. A real tap below these
levels has no label, so it counts as a false detection, never as a missed tap. Thus the missed taps
of a microphone gate at 25 dB or more, and of an IMU gate, are biased low.

Gates (they apply to the detections of the detector, and the 0.25 s refractory period of the
detector stays unchanged):

- microphone only: the level is at least M dB;
- same board: the microphone level is at least M dB, and the IMU of the same board is at least I dB;
- k boards: the detections of the boards within 30 ms form an event. The event passes if one board
  reaches M dB and at least k boards reach I dB.

The gates use the boards that all analysed sessions have.

With `--include-noise`, the script also analyses the `noise_*` takes (no taps), where each detection
is false. It skips `noise_aborted*`, because these takes contain taps.

The script only reads the data directory.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from touchwood.board import HOP, IMU_AFTER_S, IMU_BEFORE_S, BoardTake, use_shared_clock
from touchwood.gating import event_gate, gate_errors, match_one_to_one, merge_events
from touchwood.sync import FS
from touchwood.taps import detect_onsets, frame_energy

TOLERANCE_S = 0.03  # match tolerance between a detection and a labelled tap
DETECTOR_THRESHOLD_DB = 15.0  # default of detect_onsets
DETECTOR_REFRACTORY_S = 0.25  # default of detect_onsets

IMU_FLOOR_WINDOW_S = 2.0
IMU_FLOOR_GAP_S = 0.05  # The floor ends this long before the event.
IMU_FLOOR_SEGMENT_S = 0.1
IMU_FLOOR_MINIMUM_S = 0.3  # shortest history for a floor

MICROPHONE_THRESHOLDS_DB = (15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0)
IMU_THRESHOLDS_DB = (4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0, 40.0)
GATE_MICROPHONE_DB = (15.0, 25.0, 35.0)  # microphone thresholds that are combined with the IMU gate
# A chosen gate can miss this share of the labelled taps more than the detector without a gate.
SELECTION_EXTRA_MISS_SHARE = 0.01

PROTOCOL_TAPS = 256  # 16 x 8 points, 2 taps each (session notes in takes.csv)
# Rows that the operator did not tap. The labels of this take need `--missing-row 3`.
SKIPPED_ROWS = {("20261208_table1_s2", "sequence_pass1_2taps_rowmajor_165039"): 1}
TAPS_PER_ROW = 32
NOISE_WITH_TAPS = "noise_aborted"

CAUSES = (
    "below the detector threshold",
    "no rising edge (energy already above the threshold)",
    "refractory period after a false detection",
    "refractory period after a detected tap",
    "other",
)


@dataclass
class BoardResult:
    """Detections of one board in one take. Positions are audio sample indices."""

    detections: np.ndarray
    times: np.ndarray  # seconds from the start of the take
    microphone_db: np.ndarray
    low_db: np.ndarray
    imu_db: np.ndarray
    onsets: np.ndarray  # labelled onsets
    match: np.ndarray  # labelled tap of each detection, or -1
    missed: list[dict]
    live_count: int | None


@dataclass
class TakeResult:
    session: str
    take: str
    noise: bool
    seconds: float
    shared_clock: bool
    expected_taps: int
    boards: dict[str, BoardResult]
    tap_times: np.ndarray
    weak_labels: int  # labels that needed the IMU in the labeller on host time
    event_times: np.ndarray
    event_microphone_db: np.ndarray
    event_imu_db: np.ndarray  # one column per gate board
    rejected: list[dict]


def imu_floor_db(board: BoardTake, sample: float) -> float:
    """Peak accelerometer deviation around an audio sample, in dB above the quiet floor before it."""
    index = round(board.imu_index(sample))
    rate = board.imu_rate
    first, last = index - int(IMU_BEFORE_S * rate), index + int(IMU_AFTER_S * rate)
    start = max(0, index - int(IMU_FLOOR_WINDOW_S * rate))
    stop = index - int(IMU_FLOOR_GAP_S * rate)
    if first < 0 or last > len(board.accel) or stop - start < int(IMU_FLOOR_MINIMUM_S * rate):
        return float("nan")
    history = board.accel[start:stop]
    length = int(IMU_FLOOR_SEGMENT_S * rate)
    segments = [history[i : i + length] for i in range(len(history) % length, len(history) - length + 1, length)]
    levels = [np.sqrt(np.mean((segment - np.median(segment, axis=0)) ** 2)) for segment in segments]
    noise = np.median(levels) + 1e-9
    peak = np.abs(board.accel[first:last] - np.median(history, axis=0)).max()
    return float(20 * np.log10(peak / noise))


IMU_REFERENCES = {
    "floor": imu_floor_db,  # quiet floor over 2 s
    "labeller": BoardTake.imu_level,  # RMS of [-300, -50] ms, as scripts/label_sequence.py
}


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def find_takes(root: Path) -> dict[tuple[str, str, str], dict[str, Path]]:
    """Board files of each take. The key is (session, take label, stamp)."""
    takes: dict[tuple[str, str, str], dict[str, Path]] = {}
    for path in sorted(root.glob("*/*.npz")):
        board, *label, stamp = path.stem.split("_")
        takes.setdefault((path.parent.name, "_".join(label), stamp), {})[board] = path
    return takes


def labelled_csv(directory: Path, label: str, stamp: str, kind: str) -> Path:
    stamped = directory / f"{label}_{stamp}_{kind}.csv"
    return stamped if stamped.exists() else directory / f"{label}_{kind}.csv"


def missed_taps(
    detections: np.ndarray,
    match: np.ndarray,
    onsets: np.ndarray,
    audio: np.ndarray,
    rows: list[dict],
) -> list[dict]:
    """Cause of each labelled tap that no detection matches."""
    tolerance = TOLERANCE_S * FS
    # The same broadband energy and floor as the detector.
    energy = 10 * np.log10(frame_energy(audio) + 1e-9)
    floor = np.median(energy)
    rising_edges = detect_onsets(audio, FS, refractory_s=0.0)
    found = []
    for tap in sorted(set(range(len(onsets))) - set(match[match >= 0].tolist())):
        onset = onsets[tap]
        frames = slice(max(0, int((onset - tolerance) // HOP)), int((onset + tolerance) // HOP) + 1)
        level = float(energy[frames].max() - floor)
        near = rising_edges[np.abs(rising_edges - onset) <= tolerance]
        blocker = None
        if len(near):
            edge = near[np.argmin(np.abs(near - onset))]
            # The refractory period starts at an accepted detection and applies to the rising edge.
            before = np.flatnonzero((detections < edge) & (edge - detections < DETECTOR_REFRACTORY_S * FS))
            blocker = int(before[-1]) if len(before) else None
        if level < DETECTOR_THRESHOLD_DB:
            cause = CAUSES[0]
        elif not len(near):
            cause = CAUSES[1]
        elif blocker is None:
            cause = CAUSES[4]
        elif match[blocker] < 0:
            cause = CAUSES[2]
        else:
            cause = CAUSES[3]
        found.append(
            {
                "tap_index": tap,
                "tap": int(rows[tap]["tap"]),
                "cause": cause,
                "broadband_db": level,
                "blocker": blocker,
                "blocker_before_s": None if blocker is None else (onset - detections[blocker]) / FS,
                "previous_tap_detected": blocker is not None and tap > 0 and match[blocker] == tap - 1,
            }
        )
    return found


def analyse_take(
    session: str,
    label: str,
    stamp: str,
    files: dict[str, Path],
    gate_boards: list[str],
    imu_level: Callable[[BoardTake, float], float],
) -> TakeResult:
    take = f"{label}_{stamp}"
    noise = label.startswith("noise")
    directory = next(iter(files.values())).parent
    rows = [] if noise else read_csv(labelled_csv(directory, label, stamp, "labels"))
    rejected = [] if noise else read_csv(labelled_csv(directory, label, stamp, "rejected"))
    takes_log = read_csv(directory / "takes.csv")
    live = next((row for row in takes_log if row["label"] == label and row["stamp"] == stamp), {})
    boards = {name: BoardTake(name, path) for name, path in sorted(files.items())}
    # The same time base as the labeller, from all boards of the take.
    shared = use_shared_clock(boards)
    origin = min(float(board.time(0)) for board in boards.values())

    onsets = {name: np.array([float(row[f"onset_{name}"]) for row in rows]) for name in boards}
    tap_times = np.empty(0)
    if rows:
        all_times = np.min([boards[name].time(onsets[name]) for name in boards], axis=0) - origin
        stored = np.array([float(row["host_time_s"]) for row in rows])
        if np.max(np.abs(all_times - stored)) > 0.001:
            raise ValueError(f"{session}/{take}: the time base differs from the labels CSV")
        tap_times = np.min([boards[name].time(onsets[name]) for name in gate_boards], axis=0) - origin

    results = {}
    for name, board in boards.items():
        audio = board.audio.astype(np.float32)
        detections = detect_onsets(audio, FS)
        match = match_one_to_one(detections, onsets[name], TOLERANCE_S * FS)
        levels = np.array([board.levels(int(d)) for d in detections]).reshape(-1, 2)
        results[name] = BoardResult(
            detections=detections,
            times=board.time(detections) - origin,
            microphone_db=levels[:, 0],
            low_db=levels[:, 1],
            imu_db=np.array([imu_level(board, d) for d in detections]),
            onsets=onsets[name],
            match=match,
            missed=missed_taps(detections, match, onsets[name], audio, rows) if rows else [],
            live_count=int(live[f"taps_{name}"]) if live.get(f"taps_{name}") else None,
        )

    times = np.concatenate([results[name].times for name in gate_boards])
    microphone = np.concatenate([results[name].microphone_db for name in gate_boards])
    event = merge_events(times, TOLERANCE_S)
    count = int(event.max()) + 1 if len(event) else 0
    event_times = np.array([times[event == i].min() for i in range(count)])
    event_microphone = np.array([microphone[event == i].max() for i in range(count)])
    event_imu = np.array(
        [[imu_level(boards[name], boards[name].sample(t + origin)) for name in gate_boards] for t in event_times]
    ).reshape(count, len(gate_boards))

    expected = 0 if noise else PROTOCOL_TAPS - TAPS_PER_ROW * SKIPPED_ROWS.get((session, take), 0)
    return TakeResult(
        session=session,
        take=take,
        noise=noise,
        seconds=len(boards[gate_boards[0]].audio) / FS,
        shared_clock=shared,
        expected_taps=expected,
        boards=results,
        tap_times=tap_times,
        weak_labels=sum("weak tap" in row["reason"] for row in rows),
        event_times=event_times,
        event_microphone_db=event_microphone,
        event_imu_db=event_imu,
        rejected=rejected,
    )


# --------------------------------------------------------------------------- gates
# A gate is a tuple (M, I, k). For the same-board gate, k is "same". k = 0 is the microphone only.


def event_gates(board_count: int) -> list[tuple]:
    microphone_only = [(microphone, None, 0) for microphone in MICROPHONE_THRESHOLDS_DB]
    return microphone_only + list(
        itertools.product(GATE_MICROPHONE_DB, IMU_THRESHOLDS_DB, range(1, board_count + 1)),
    )


def board_gates() -> list[tuple]:
    microphone_only = [(microphone, None, 0) for microphone in MICROPHONE_THRESHOLDS_DB]
    same_board = itertools.product(GATE_MICROPHONE_DB, IMU_THRESHOLDS_DB, ["same"])
    return microphone_only + list(same_board)


def board_passes(result: BoardResult, gate: tuple) -> np.ndarray:
    microphone_threshold, imu_threshold, _ = gate
    passes = result.microphone_db >= microphone_threshold
    if imu_threshold is not None:
        passes &= result.imu_db >= imu_threshold
    return passes


def event_passes(take: TakeResult, gate: tuple) -> np.ndarray:
    microphone_threshold, imu_threshold, boards_required = gate
    return event_gate(
        take.event_microphone_db,
        take.event_imu_db,
        microphone_threshold,
        0.0 if imu_threshold is None else imu_threshold,
        boards_required,
    )


def board_errors(takes: list[TakeResult], name: str, gate: tuple) -> np.ndarray:
    """(false detections, missed taps) of one board, over the takes."""
    return np.sum(
        [
            gate_errors(
                take.boards[name].detections,
                board_passes(take.boards[name], gate),
                take.boards[name].onsets,
                TOLERANCE_S * FS,
            )
            for take in takes
        ],
        axis=0,
    )


def event_errors(takes: list[TakeResult], gate: tuple) -> np.ndarray:
    """(false events, missed taps) over the takes."""
    return np.sum(
        [gate_errors(take.event_times, event_passes(take, gate), take.tap_times, TOLERANCE_S) for take in takes],
        axis=0,
    )


def choose_gate(errors: dict[tuple, np.ndarray], references: int) -> tuple:
    """Gate with the fewest false detections that loses almost no more taps than the detector alone.

    A tie goes to fewer missed taps, then to lower thresholds.
    """
    limit = errors[(DETECTOR_THRESHOLD_DB, None, 0)][1] + SELECTION_EXTRA_MISS_SHARE * references
    allowed = [gate for gate, (_, missed) in errors.items() if missed <= limit]

    def order(gate):
        microphone, imu, boards = gate
        return (*errors[gate], -1.0 if imu is None else imu, 0 if boards == "same" else boards, microphone)

    return min(allowed, key=order)


def describe(gate: tuple) -> str:
    microphone, imu, boards = gate
    if imu is None:
        return f"microphone >= {microphone:.0f} dB"
    return f"microphone >= {microphone:.0f} dB, IMU >= {imu:.0f} dB on " + (
        "the same board" if boards == "same" else f"{boards} board(s)"
    )


# --------------------------------------------------------------------------- report


def table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows] + [""]


def median(values: list[float]) -> str:
    return f"{np.median(values):.2f}" if values else "-"


def count_tables(takes: list[TakeResult]) -> list[str]:
    rows = []
    compared, different = 0, 0
    for take in takes:
        for name, result in take.boards.items():
            live = result.live_count
            compared += live is not None
            different += live is not None and live != len(result.detections)
            false = int((result.match < 0).sum())
            rows.append(
                [
                    f"{take.session}/{take.take}",
                    name,
                    "-" if live is None else live,
                    len(result.detections),
                    false,
                    len(result.onsets),
                    len(result.missed),
                ]
            )
    lines = ["## Detector counts", ""]
    lines += [f"{compared - different} of {compared} detection counts are equal to the live counts of takes.csv.", ""]
    return lines + table(["take", "board", "live", "detections", "false", "labelled taps", "missed"], rows)


def label_tables(takes: list[TakeResult]) -> list[str]:
    rows = []
    for take in takes:
        if take.noise:
            continue
        labelled = len(take.tap_times)
        imu_required = labelled if take.shared_clock else take.weak_labels
        rows.append(
            [
                f"{take.session}/{take.take}",
                take.expected_taps,
                labelled,
                take.expected_taps - labelled,
                "shared" if take.shared_clock else "host",
                imu_required,
            ]
        )
    lines = ["## Labelled taps and taps of the protocol", ""]
    lines += ["The last column counts the labels that the labeller accepted only with an IMU peak of 12 dB.", ""]
    return lines + table(["take", "protocol", "labelled", "difference", "clock", "labels that need the IMU"], rows)


def miss_tables(takes: list[TakeResult]) -> list[str]:
    lines = ["## Missed taps by cause (no gate)", ""]
    for session, group in itertools.groupby(takes, key=lambda take: take.session):
        pairs = [(take, name, result) for take in group if not take.noise for name, result in take.boards.items()]
        if not pairs:
            continue
        missed = [(take, name, result, miss) for take, name, result in pairs for miss in result.missed]
        rows = []
        for cause in CAUSES:
            selected = [miss for *_, miss in missed if miss["cause"] == cause]
            taps = Counter(miss["tap"] for miss in selected)
            blocked = [miss["blocker_before_s"] for miss in selected if miss["blocker"] is not None]
            rows.append([cause, len(selected), taps[1], taps[2], median(blocked)])
        assert sum(row[1] for row in rows) == len(missed)
        lines += [f"### {session}", ""]
        lines += table(
            ["cause", "missed board taps", "tap 1", "tap 2", "median seconds from the blocking detection"], rows
        )
        lines += blocker_tables(missed)
    return lines


def blocker_tables(missed: list[tuple]) -> list[str]:
    """Properties of the false detections that start the refractory period of a missed tap."""
    microphone, imu, after_tap, reasons = [], [], [], Counter()
    for take, _, result, miss in missed:
        if miss["cause"] != CAUSES[2]:
            continue
        blocker = miss["blocker"]
        microphone.append(result.microphone_db[blocker])
        imu.append(result.imu_db[blocker])
        earlier = result.onsets[result.onsets < result.detections[blocker]]
        if len(earlier):
            after_tap.append((result.detections[blocker] - earlier.max()) / FS)
        reasons[reason_key(rejected_reason(take, result.times[blocker]))] += 1
    if not microphone:
        return []
    summary = (
        f"Blocking false detections: median microphone level {median(microphone)} dB, "
        f"median IMU level {median(imu)} dB, median time after the previous labelled tap {median(after_tap)} s."
    )
    lines = [summary, ""]
    return lines + table(["reason in the rejected CSV (within 30 ms)", "count"], list(reasons.most_common()))


def rejected_reason(take: TakeResult, time: float) -> str:
    near = [(abs(float(row["time_s"]) - time), row["reason"]) for row in take.rejected]
    near = [item for item in near if item[0] <= TOLERANCE_S]
    return min(near)[1] if near else ""


def reason_key(reason: str) -> str:
    if not reason:
        return "not in the rejected CSV"
    return re.sub(r"-?\d[\d.]*", "N", reason.split(" (")[0].split(",")[0])


def false_reason_tables(takes: list[TakeResult]) -> list[str]:
    lines = ["## False detections by the reason of the labeller", ""]
    for session, group in itertools.groupby(takes, key=lambda take: take.session):
        reasons = Counter(
            reason_key(rejected_reason(take, result.times[i]))
            for take in group
            if not take.noise
            for result in take.boards.values()
            for i in np.flatnonzero(result.match < 0)
        )
        if reasons:
            lines += [f"### {session}", ""] + table(["reason", "false detections"], list(reasons.most_common()))
    return lines


def sweep_tables(sessions: dict[str, list[TakeResult]], gate_boards: list[str]) -> list[str]:
    lines = ["## Gate sweeps (false / missed)", ""]
    for session, takes in sessions.items():
        taps = sum(len(take.tap_times) for take in takes)
        lines += [f"### {session}: {taps} labelled taps", ""]
        lines += ["Detections of one board, summed over the boards:", ""]
        rows = [
            [describe(gate), "{}/{}".format(*sum(board_errors(takes, name, gate) for name in gate_boards))]
            for gate in board_gates()
        ]
        lines += table(["gate", "false/missed board taps"], rows)
        lines += ["Events of all gate boards:", ""]
        rows = [[describe(gate), "{}/{}".format(*event_errors(takes, gate))] for gate in event_gates(len(gate_boards))]
        lines += table(["gate", "false events/missed taps"], rows)
    return lines


def cross_session_tables(
    sessions: dict[str, list[TakeResult]], noise: list[TakeResult], gate_boards: list[str]
) -> list[str]:
    lines = ["## Thresholds chosen on one session and evaluated on another", ""]
    if len(sessions) < 2:
        return lines + ["Only one session has labelled takes. The sweeps above are exploratory.", ""]
    rule = (
        "The choice is the gate with the fewest false detections that misses at most "
        f"{SELECTION_EXTRA_MISS_SHARE:.0%} of the labelled taps more than the detector without a gate."
    )
    lines += [rule, ""]
    detector = (DETECTOR_THRESHOLD_DB, None, 0)
    kinds = {
        "k boards": (
            event_gates(len(gate_boards)),
            lambda takes, gate: event_errors(takes, gate),
            lambda takes: sum(len(take.tap_times) for take in takes),
        ),
        "same board": (
            board_gates(),
            lambda takes, gate: sum(board_errors(takes, name, gate) for name in gate_boards),
            lambda takes: len(gate_boards) * sum(len(take.tap_times) for take in takes),
        ),
    }
    rows, chosen = [], []
    for kind, (gates, errors_of, references_of) in kinds.items():
        errors = {session: {gate: errors_of(takes, gate) for gate in gates} for session, takes in sessions.items()}
        best = {session: choose_gate(errors[session], references_of(takes)) for session, takes in sessions.items()}
        for source, target in itertools.permutations(sessions, 2):
            gate = best[source]
            chosen.append((kind, source, target, gate))
            rows.append(
                [
                    kind,
                    source,
                    target,
                    describe(gate),
                    "{}/{}".format(*errors[source][gate]),
                    "{}/{}".format(*errors[target][gate]),
                    "{}/{}".format(*errors[target][detector]),
                    f"{'{}/{}'.format(*errors[target][best[target]])} ({describe(best[target])})",
                    references_of(sessions[target]),
                ]
            )
    lines += table(
        [
            "gate type",
            "chosen on",
            "evaluated on",
            "gate",
            "false/missed on the choice session",
            "false/missed on the evaluation session",
            "evaluation session without gate",
            "best gate of the evaluation session itself",
            "taps",
        ],
        rows,
    )
    lines += ["## Events of the k-board gates and taps of the protocol", ""]
    lines += ["This comparison does not use the labels.", ""]
    gates = {"detector": detector}
    gates |= {f"chosen on {source}": gate for kind, source, _, gate in chosen if kind == "k boards"}
    rows = [
        [
            f"{take.session}/{take.take}",
            take.expected_taps,
            *(int(event_passes(take, gate).sum()) for gate in gates.values()),
        ]
        for takes in sessions.values()
        for take in takes
    ]
    lines += table(["take", "protocol", *(f"{choice}: {describe(gate)}" for choice, gate in gates.items())], rows)
    if noise:
        lines += ["## Noise takes: each detection or event is false", ""]
        rows = []
        without_gate = [("k boards", None, None, detector), ("same board", None, None, detector)]
        for take in noise:
            counts = []
            for kind, _, _, gate in [*without_gate, *chosen]:
                if kind == "k boards":
                    counts.append(int(event_passes(take, gate).sum()))
                else:
                    counts.append(sum(int(board_passes(take.boards[name], gate).sum()) for name in gate_boards))
            rows.append([f"{take.session}/{take.take}", f"{take.seconds:.0f}", *counts])
        header = ["take", "seconds", "events without gate", "board detections without gate"]
        header += [
            f"{'events' if kind == 'k boards' else 'board detections'}, chosen on {source}: {describe(gate)}"
            for kind, source, _, gate in chosen
        ]
        lines += table(header, rows)
    return lines


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def detection_rows(takes: list[TakeResult]) -> list[dict]:
    return [
        {
            "session": take.session,
            "take": take.take,
            "board": name,
            "sample": int(sample),
            "time_s": f"{result.times[i]:.4f}",
            "microphone_db": f"{result.microphone_db[i]:.1f}",
            "low_db": f"{result.low_db[i]:.1f}",
            "imu_db": "" if np.isnan(result.imu_db[i]) else f"{result.imu_db[i]:.1f}",
            "kind": "tap" if result.match[i] >= 0 else "false",
            "reason": "" if result.match[i] >= 0 else rejected_reason(take, result.times[i]),
        }
        for take in takes
        for name, result in take.boards.items()
        for i, sample in enumerate(result.detections)
    ]


def missed_rows(takes: list[TakeResult]) -> list[dict]:
    return [
        {
            "session": take.session,
            "take": take.take,
            "board": name,
            "onset": f"{result.onsets[miss['tap_index']]:.1f}",
            "tap": miss["tap"],
            "cause": miss["cause"],
            "broadband_db": f"{miss['broadband_db']:.1f}",
            "blocking_detection_before_s": "" if miss["blocker"] is None else f"{miss['blocker_before_s']:.3f}",
            "blocking_detection_matches_previous_tap": miss["previous_tap_detected"],
        }
        for take in takes
        for name, result in take.boards.items()
        for miss in result.missed
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "raw")
    parser.add_argument("--output", type=Path, required=True, help="folder of the tables and CSV files")
    parser.add_argument("--include-noise", action="store_true", help="also analyse the noise_* takes (no taps)")
    parser.add_argument(
        "--imu-reference", choices=sorted(IMU_REFERENCES), default="floor", help="noise reference of the IMU level"
    )
    args = parser.parse_args()

    selected = {}
    for (session, label, stamp), files in find_takes(args.data).items():
        directory = args.data / session
        noise = label.startswith("noise")
        if noise and (not args.include_noise or label.startswith(NOISE_WITH_TAPS)):
            continue
        if noise or labelled_csv(directory, label, stamp, "labels").exists():
            selected[session, label, stamp] = files
    # Noise takes alone do not add a session.
    labelled_sessions = {session for session, label, _ in selected if not label.startswith("noise")}
    selected = {key: files for key, files in selected.items() if key[0] in labelled_sessions}
    if not selected:
        raise SystemExit(f"no labelled take under {args.data}")
    gate_boards = sorted(set.intersection(*(set(files) for files in selected.values())))

    results = []
    for (session, label, stamp), files in selected.items():
        print(f"analysing {session}/{label}_{stamp}: boards {sorted(files)}")
        results.append(analyse_take(session, label, stamp, files, gate_boards, IMU_REFERENCES[args.imu_reference]))

    noise = [take for take in results if take.noise]
    sessions: dict[str, list[TakeResult]] = {}
    for take in results:
        if not take.noise:
            sessions.setdefault(take.session, []).append(take)

    lines = ["# Gate analysis", "", f"Gate boards: {', '.join(gate_boards)}. IMU reference: {args.imu_reference}.", ""]
    lines += count_tables(results)
    lines += label_tables(results)
    lines += miss_tables(results)
    lines += false_reason_tables(results)
    lines += cross_session_tables(sessions, noise, gate_boards)
    lines += sweep_tables(sessions, gate_boards)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "gating_tables.md").write_text("\n".join(lines))
    write_csv(args.output / "detections.csv", detection_rows(results))
    write_csv(args.output / "missed_taps.csv", missed_rows(results))
    print(f"written: {args.output}")


if __name__ == "__main__":
    main()
