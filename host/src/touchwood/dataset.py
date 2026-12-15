"""Datasets: real recordings -> tap windows, a synthetic stand-in, and the model input format.

Raw dataset format (a dict of numpy arrays, N taps):
    audio_<b>  (N, AUDIO_LEN) int16/float   microphone window of board b, starting PRE samples before the onset
    imu_<b>    (N, IMU_LEN, 6) float        IMU window of board b (optional)
    y          (N,) int                     zone index
    group      (N,) str                     recording session (for session-wise splits)
    t_<b>      (N,) float                   onset time of board b on one shared clock, in milliseconds
                                            (optional, see `load_recordings`)
    onset_<b>  (N,) float                   onset of the tap in the audio of board b of its take, as a
                                            fractional sample index
    ws_<b>     (N,) float                   time of the first sample of `audio_<b>` on the same shared clock,
                                            in milliseconds. It is NaN unless the take has USB sync frames
                                            for every board (`time_source` `sync_frames`)
    confidence (N,) str                     label confidence or ``ungraded``
    condition  (N,) str                     take condition or ``unknown``
    take_label (N,) str                     take label from the filename
    take_stamp (N,) str                     take stamp from the filename
    tap_pair   (N,) int                     first label row of the pair within its take, or -1
    imu_valid  (N,) bool                    the IMU windows of every board with IMU data are finite

`load_recordings` never mixes USB and host clocks within one take. It uses host time for every
board when every board lacks usable sync data and has host arrival times. Otherwise it returns NaN
times for boards without a common usable clock.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from .features import AUDIO_LEN, IMU_AXES, IMU_LEN
from .features import AUDIO_RATE_HZ as FS
from .features import LOGE_SCALE as LOGE_SCALE  # noqa: PLC0414 - public export
from .features import prepare as prepare  # noqa: PLC0414 - public export
from .sync import BLOCK, align, fit_take, lower_envelope_fit, usable
from .taps import (
    CONFIDENCE_LEVELS,
    GUIDED_POINT_LABEL,
    TAP_PRE_SECONDS,
    causal_high_pass,
    confidence_mask,
    cut_windows,
    detect_guided_onsets,
    detect_onsets,
    match_onsets,
    pick_onset,
)

PRE = round(TAP_PRE_SECONDS * FS)
IMU_PRE = 4  # IMU samples kept before the audio onset


def subset(d: dict, idx: np.ndarray) -> dict:
    return {k: v[idx] for k, v in d.items()}


# --------------------------------------------------------------------------- real recordings


def parse_name(path: Path) -> tuple[str, str, str]:
    """`<board>_<label>_<stamp>.npz` -> (board, label, stamp). Labels may contain underscores."""
    parts = path.stem.split("_")
    return parts[0], "_".join(parts[1:-1]), parts[-1]


def pair_runs(point_labels: np.ndarray) -> np.ndarray:
    """`tap_pair` of each row: the first row of a run of exactly two rows with the same tap-point label, else -1.

    A labelled take can hold several runs (one per square). A guided take holds one run: every row
    has the take's point label, so a guided point take with exactly two taps (one double tap,
    recorded with `--taps 2`) forms one pair, and a take with any other tap count forms none.
    """
    pair = np.full(len(point_labels), -1)
    for point, run in groupby(range(len(point_labels)), key=point_labels.__getitem__):
        indices = list(run)
        if len(indices) == 2 and GUIDED_POINT_LABEL.fullmatch(point):
            pair[indices] = indices[0]
    return pair


def refine_onsets(audio: np.ndarray, coarse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Refine each coarse onset with the sample-level picker.

    Returns the onsets (fractional samples) and a mask of the onsets that the picker did not find.
    Such an onset keeps its coarse value.
    """
    signal = audio.astype(np.float64)
    causal = causal_high_pass(signal - np.median(signal), FS)
    picked = np.array([pick_onset(causal, onset) for onset in coarse])
    missed = np.isnan(picked)
    return np.where(missed, coarse, picked), missed


def load_recordings(
    root: Path,
    tol_s: float = 0.03,
    boards: tuple[str, ...] | None = None,
    min_confidence: str | None = None,
    drop_invalid_imu: bool = True,
    audio_margin: int = 0,
    imu_margin: int = 0,
    *,
    session: str | None = None,
) -> tuple[dict, list[str]]:
    """Build a raw dataset from recording files.

    Set `session` to load only the recording folder with that name. When `boards` is None,
    the loader requires every take to contain all boards found in the selected folders.

    A ``<label>_<stamp>_labels.csv`` or ``<label>_labels.csv`` file next to a take defines each
    tap and its per-board onset. Each run of exactly two rows with the same point label defines
    a pair before any windows or confidence grades are filtered. A guided point take (label
    ``p<column>_<row>``, no labels CSV) follows the same rule on its detected taps: a take with
    exactly two taps, recorded for example with ``--taps 2`` as one natural double tap, forms one
    pair, and any other tap count forms none. The session, label and stamp
    identify the take. The condition comes from the matching row in ``takes.csv``.
    Other takes use onset detection and matching. For guided
    point takes with sync frames on every board, the detector filters the table ringing
    before it finds the impacts. ``taps.pick_onset`` then refines each onset of each board,
    before the loader matches the boards. If the picker finds no onset on one board of a matched
    tap, all the boards of that tap keep the coarse onset, and the loader prints the number of
    these taps. IMU windows start
    ``IMU_PRE`` samples before the audio onset and contain ``IMU_LEN`` samples. A missing window
    is filled with NaN. The timestamp fits align audio and IMU to about two IMU samples. Boards
    without IMU fields have no IMU output. Takes with sequence gaps are rejected.

    Sync frames have priority for ``t_<board>``. Without sync frames, the lower-envelope fit of
    ``audio_host_time`` against sample index supplies the time. ``time_source`` records
    ``sync_frames``, ``host_arrival_time`` or ``unavailable`` for each tap. Missing
    host times produce NaN. ``ws_<board>`` is the shared time of the first sample of the audio window
    (margin included). It needs sync frames: the host arrival time is too coarse for a waveform delay. ``min_confidence`` can be ``low``, ``medium``, or ``high`` and filters labelled
    taps. The default keeps every tap. Taps without a grade use ``ungraded`` and pass every
    confidence threshold. A tap whose IMU
    window is missing or rejected (window outside the IMU stream, take without IMU data, or a board
    with an IMU FIFO overrun in that take) has NaN rows and ``imu_valid`` False. Such taps are dropped
    by default, with every other per-tap array, so their audio goes too. Set
    ``drop_invalid_imu=False`` to keep them. A board without any finite IMU window (no IMU data, or every window rejected) has no ``imu_<board>`` key.

    ``audio_margin`` and ``imu_margin`` (default 0) add that many samples on each
    side of every audio and IMU window, for a random crop in training. The windows then contain
    ``AUDIO_LEN + 2 * audio_margin`` and ``IMU_LEN + 2 * imu_margin`` samples, and the centre crop
    is the window without a margin. The margin never changes the set of taps: the window without
    the margin must fit in the stream, and a margin past a stream edge repeats the edge sample.
    """
    if min_confidence is not None and min_confidence not in CONFIDENCE_LEVELS:
        raise ValueError("min_confidence must be low, medium, high, or None")
    takes = defaultdict(dict)
    for path in sorted(Path(root).glob("*/*.npz")):
        if session is not None and path.parent.name != session:
            continue
        board, label, stamp = parse_name(path)
        if not label.startswith("noise"):
            takes[(path.parent.name, label, stamp)][board] = path
    if boards is None:
        boards = tuple(sorted({b for per_board in takes.values() for b in per_board}))
    kept = {}
    for key, per_board in sorted(takes.items()):
        if set(boards) <= set(per_board):
            kept[key] = per_board
        else:
            session, label, stamp = key
            print(f"skip {session}/{label}_{stamp}: boards {sorted(per_board)}, needs {list(boards)}")
    conditions = {}
    for session in sorted({key[0] for key in kept}):
        path = Path(root) / session / "takes.csv"
        if path.exists():
            with path.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    conditions[session, row.get("label"), row.get("stamp")] = (row.get("condition") or "").strip()
    labels = []
    labelled_takes = {}
    for session, label, stamp in kept:
        folder = Path(root) / session
        path = folder / f"{label}_{stamp}_labels.csv"
        if not path.exists():
            path = folder / f"{label}_labels.csv"
        if path.exists():
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            labelled_takes[session, label, stamp] = rows
            labels.extend(row["label"] for row in rows)
        else:
            labels.append(label)
    labels = sorted(set(labels))
    out = defaultdict(list)
    time_sources: list[str] = []
    rejected_gap = False

    def host_fit(data: dict) -> tuple[float, float] | None:
        if "audio_host_time" not in data or "seq" not in data or len(data["audio_host_time"]) < 2:
            return None
        sample_index = audio_sample_index(data, np.arange(len(data["seq"])) * BLOCK + (BLOCK - 1)) + 1
        try:
            slope, intercept, _ = lower_envelope_fit(sample_index, data["audio_host_time"])
        except ValueError:
            return None
        return slope, intercept

    def audio_sample_index(data: dict, array_index: np.ndarray | float) -> np.ndarray:
        """Map an audio array index to the hardware sample index.

        The sync block index exposes a hidden microphone overrun. Without it, old recordings can
        only use the contiguous sequence number and cannot correct an overrun.
        """
        sequence = np.asarray(data["seq"], dtype=np.int64)
        index = np.asarray(array_index, dtype=np.float64)
        block = np.clip(np.floor(index / BLOCK).astype(int), 0, len(sequence) - 1)
        offset = np.zeros(len(sequence), dtype=np.float64)
        if len(data.get("sync_seq", ())) and len(data.get("sync_block", ())):
            sync_sequence = np.asarray(data["sync_seq"], dtype=np.int64)
            sync_block = np.asarray(data["sync_block"], dtype=np.int64)
            order = np.argsort(sync_sequence)
            sync_sequence = sync_sequence[order]
            sync_offset = sync_block[order] - sync_sequence
            offset_index = np.clip(
                np.searchsorted(sync_sequence, sequence, side="right") - 1, 0, len(sync_sequence) - 1
            )
            offset = sync_offset[offset_index]
        result = (sequence[block] - sequence[0] + offset[block]) * BLOCK + (index - block * BLOCK)
        return result

    def cut_imu(data: dict, onset: float) -> np.ndarray | None:
        fields = ("imu", "imu_frame_seq", "imu_frame_len", "imu_frame_timestamp", "audio_timestamp")
        if not all(name in data for name in fields) or len(data["imu"]) == 0:
            return None
        key = id(data)
        if key not in imu_maps:
            sequence = np.asarray(data["seq"], dtype=np.int64)
            audio_index = audio_sample_index(data, np.arange(len(sequence)) * BLOCK + (BLOCK - 1)) + 1
            audio_time = np.unwrap(np.asarray(data["audio_timestamp"], dtype=np.float64), period=2.0**32)
            audio_fit = np.polyfit(audio_index.astype(float), audio_time, 1)
            frame_sequence = np.asarray(data["imu_frame_seq"], dtype=np.int64)
            frame_index = frame_sequence - frame_sequence[0] + np.asarray(data["imu_frame_len"], dtype=np.int64) - 1
            frame_time = np.unwrap(np.asarray(data["imu_frame_timestamp"], dtype=np.float64), period=2.0**32)
            imu_fit = np.polyfit(frame_index.astype(float), frame_time, 1)
            imu_maps[key] = (audio_fit, imu_fit)
        audio_fit, imu_fit = imu_maps[key]
        target_time = float(np.polyval(audio_fit, audio_sample_index(data, onset)))
        start = round((target_time - imu_fit[1]) / imu_fit[0]) - IMU_PRE - imu_margin
        length = IMU_LEN + 2 * imu_margin
        # The tap set must not depend on the margin: the nominal window must fit, the margin is padded.
        if start + imu_margin < 0 or start + imu_margin + IMU_LEN > len(data["imu"]):
            return None
        left, right = max(0, -start), max(0, start + length - len(data["imu"]))
        window = np.asarray(data["imu"])[max(0, start) : min(len(data["imu"]), start + length)]
        return np.pad(window, [(left, right), (0, 0)], mode="edge")

    for (session, label, stamp), per_board in kept.items():
        imu_maps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        files = {board: dict(np.load(per_board[board])) for board in boards}
        gap_reason = None
        for board in boards:
            sequence = np.asarray(files[board].get("seq", []), dtype=np.int64)
            if len(sequence) > 1 and np.any(np.diff(sequence) != 1):
                gap_reason = f"board {board} has gaps in seq"
                break
            frame_sequence = np.asarray(files[board].get("imu_frame_seq", []), dtype=np.int64)
            frame_length = np.asarray(files[board].get("imu_frame_len", []), dtype=np.int64)
            if len(frame_sequence) > 1 and np.any(np.diff(frame_sequence) != frame_length[:-1]):
                gap_reason = f"board {board} has dropped IMU samples"
                break
        if gap_reason:
            rejected_gap = True
            print(f"skip {session}/{label}_{stamp}: {gap_reason}; sequence gaps are unsupported")
            continue
        audio = {board: files[board]["audio"] for board in boards}
        clocks = {board: fit_take(files[board]) for board in boards}
        rows = labelled_takes.get((session, label, stamp))
        if rows is not None:
            missing = [board for board in boards if any(f"onset_{board}" not in row for row in rows)]
            if missing:
                raise ValueError(f"{session}/{label}_{stamp}: labels CSV has no onset columns for boards {missing}")
            onsets = {board: np.array([float(row[f"onset_{board}"]) for row in rows]) for board in boards}
            point_labels = np.asarray([row["label"] for row in rows])
            confidence = np.asarray([(row.get("confidence") or "").strip().lower() or "ungraded" for row in rows])
            unknown = sorted(set(confidence) - {*CONFIDENCE_LEVELS, "ungraded"})
            if unknown:
                raise ValueError(f"{session}/{label}_{stamp}: unknown confidence values {unknown}")
            pair = pair_runs(point_labels)
        else:
            guided = GUIDED_POINT_LABEL.fullmatch(label) and all(
                len(data.get("sync_seq", ())) for data in files.values()
            )
            detector = detect_guided_onsets if guided else detect_onsets
            detected = {board: detector(signal, FS) for board, signal in audio.items()}
            if guided:
                refined, missed = {}, {}
                for board, coarse in detected.items():
                    refined[board], missed[board] = refine_onsets(audio[board], coarse)
                # Match on whole samples.
                whole = {board: np.rint(values).astype(int) for board, values in refined.items()}
                onsets = match_onsets(whole, FS, tol_s)
                taken = {}
                for board in boards:
                    position = {value: index for index, value in enumerate(whole[board].tolist())}
                    taken[board] = np.array([position[value] for value in onsets[board].tolist()], dtype=int)
                # One missed board keeps the coarse onsets on all boards of the tap. A time
                # difference must not mix a coarse onset with a refined one.
                keep_coarse = np.logical_or.reduce([missed[board][taken[board]] for board in boards])
                for board in boards:
                    onsets[board] = np.where(keep_coarse, detected[board][taken[board]], refined[board][taken[board]])
                if keep_coarse.any():
                    print(
                        f"{session}/{label}_{stamp}: coarse onsets kept for {int(keep_coarse.sum())} of "
                        f"{len(keep_coarse)} matched taps, where the picker found none"
                    )
            else:
                onsets = match_onsets(detected, FS, tol_s)
            point_labels = np.full(len(onsets[boards[0]]), label)
            confidence = np.full(len(point_labels), "ungraded")
            pair = pair_runs(point_labels)
        ok = np.ones(len(onsets[boards[0]]), dtype=bool)
        if min_confidence is not None:
            ok &= confidence_mask(confidence, min_confidence)
        for board in boards:
            ok &= (onsets[board] - PRE >= 0) & (onsets[board] - PRE + AUDIO_LEN <= len(audio[board]))
        host_fits = {board: host_fit(files[board]) for board in boards}
        sync_residuals = align(clocks) if all(clock is not None for clock in clocks.values()) else {}
        reasons = usable(clocks, sync_residuals) if sync_residuals else []
        if reasons:
            print(f"{session}/{label}_{stamp}: no shared time: " + "; ".join(reasons))
        all_sync = all(clocks[board] is not None for board in boards) and not reasons
        all_host = all(host_fits[board] is not None for board in boards)
        count = int(ok.sum())
        for board in boards:
            audio_onsets = np.rint(onsets[board][ok]).astype(int)
            out[f"audio_{board}"].append(cut_windows(audio[board], audio_onsets, AUDIO_LEN, PRE, audio_margin))
            out[f"onset_{board}"].append(np.asarray(onsets[board][ok], dtype=float))
            if all_sync:
                times = clocks[board].frames(onsets[board][ok])
                window_starts = clocks[board].frames(audio_onsets - PRE - audio_margin)
            elif all_host:
                slope, intercept = host_fits[board]
                times = (slope * audio_sample_index(files[board], onsets[board][ok]) + intercept) * 1000.0
            else:
                times = np.full(int(ok.sum()), np.nan)
            if not all_sync:
                window_starts = np.full(int(ok.sum()), np.nan)
            out[f"t_{board}"].append(times)
            out[f"ws_{board}"].append(window_starts)
            windows = [cut_imu(files[board], onset) for onset in onsets[board][ok]]
            imu_fields = ("imu", "imu_frame_seq", "imu_frame_len", "imu_frame_timestamp", "audio_timestamp")
            overrun = bool(np.any(files[board].get("imu_frame_overrun", np.zeros(0, dtype=bool))))
            if overrun:
                print(f"{session}/{label}_{stamp}: board {board} has an IMU FIFO overrun; IMU data rejected")
            # Every take adds one IMU row per tap and board, so that all per-tap arrays keep the same
            # length. A take without IMU data or with an IMU overrun adds NaN rows; the end of the
            # function decides which taps are valid.
            nan_window = np.full((IMU_LEN + 2 * imu_margin, IMU_AXES), np.nan)
            if windows and all(field in files[board] for field in imu_fields) and not overrun:
                rows = [window if window is not None else nan_window for window in windows]
            else:
                rows = [nan_window] * count
            out[f"imu_{board}"].append(np.stack(rows) if rows else np.empty((0, IMU_LEN + 2 * imu_margin, IMU_AXES)))
        out["y"].append(np.array([labels.index(value) for value in point_labels[ok]], dtype=int))
        out["confidence"].append(confidence[ok])
        out["condition"].append(np.full(count, conditions.get((session, label, stamp)) or "unknown"))
        out["take_label"].append(np.full(count, label))
        out["take_stamp"].append(np.full(count, stamp))
        out["tap_pair"].append(pair[ok])
        out["group"].append(np.full(count, session))
        source = "sync_frames" if all_sync else "host_arrival_time" if all_host else "unavailable"
        time_sources.extend([source] * count)
        print(f"{session}/{label}_{stamp}: {count} taps")
    if not out:
        if rejected_gap:
            raise FileNotFoundError("no usable takes: every take was rejected because of sequence gaps")
        raise FileNotFoundError(f"no takes with boards {list(boards)} under {Path(root).resolve()}")
    raw = {key: np.concatenate(value) for key, value in out.items()}
    raw["time_source"] = np.asarray(time_sources)
    # A board has IMU data if at least one of its windows is finite. A board without any keeps no
    # imu_<board> key. For the other boards, a tap is valid only if all their windows are finite.
    finite = {b: np.isfinite(raw[f"imu_{b}"]).all(axis=(1, 2)) for b in boards}
    imu_boards = [b for b in boards if finite[b].any()]
    for board in boards:
        if board not in imu_boards:
            del raw[f"imu_{board}"]
    valid = np.ones(len(raw["y"]), dtype=bool)
    for board in imu_boards:
        valid &= finite[board]
    raw["imu_valid"] = valid
    if drop_invalid_imu and not valid.all():
        print(f"dropped {int((~valid).sum())} taps without a valid IMU window (drop_invalid_imu=False keeps them)")
        raw = subset(raw, valid)
    return raw, labels


def point_zone(label: str, points: tuple[int, int], zones: tuple[int, int]) -> int:
    """Zone index of a tap point label `p<column>_<row>` in a coarser grid.

    `points` is the (columns, rows) grid of the recording (16x8 in host/DATASET.md), `zones` the
    (columns, rows) grid of the model. Each dimension of `points` must be a multiple of the same
    dimension of `zones`. Zones are numbered row by row from the far left, like the points.
    """
    (pc, pr), (zc, zr) = points, zones
    if pc % zc or pr % zr:
        raise ValueError(f"a {pc}x{pr} point grid cannot be split into {zc}x{zr} zones")
    column, row = (int(n) for n in label[1:].split("_"))
    return (row // (pr // zr)) * zc + column // (pc // zc)


def merge_points(
    raw: dict, labels: list[str], points: tuple[int, int], zones: tuple[int, int]
) -> tuple[dict, list[str]]:
    """Relabel a dataset of tap points (`load_recordings`) into the zones of a coarser grid."""
    zone_of = np.array([point_zone(label, points, zones) for label in labels])
    out = dict(raw)
    out["y"] = zone_of[raw["y"]]
    return out, [f"z{i}" for i in range(zones[0] * zones[1])]


# --------------------------------------------------------------------------- synthetic data


def synthetic(
    n_per_zone: int = 100,
    grid: tuple[int, int] = (3, 3),
    table: tuple[float, float] = (1.2, 0.8),
    boards: dict[str, tuple[float, float]] | None = None,
    sessions: int = 2,
    seed: int = 0,
) -> tuple[dict, list[str]]:
    """Physics-flavoured stand-in to debug the pipeline before real data exists. NOT a result.

    Each tap excites a few plate modes whose weights depend on the tap position, propagates
    with a frequency-dependent speed and distance-dependent damping of high frequencies, and
    reflects off the four edges (image sources). The IMU sees a decaying low-frequency wobble
    whose gyro axes follow the direction of arrival. Sessions differ slightly (gain, noise,
    mode frequencies), which mimics day-to-day drift.
    """
    rng = np.random.default_rng(seed)
    lx, ly = table
    boards = boards or {"A": (0.05, ly / 2), "B": (lx - 0.05, ly / 2)}
    gx, gy = grid
    centers = [((i + 0.5) * lx / gx, (j + 0.5) * ly / gy) for j in range(gy) for i in range(gx)]
    labels = [f"z{k}" for k in range(len(centers))]
    modes = [(1, 1), (2, 1), (1, 2), (3, 1), (2, 2), (3, 2)]
    base_freqs = np.array([450, 800, 1250, 1900, 2600, 3500.0])
    t_audio = np.arange(AUDIO_LEN) / FS
    t_imu = np.arange(IMU_LEN) / 1000.0
    out = defaultdict(list)
    for s in range(sessions):
        freqs = base_freqs * rng.uniform(0.97, 1.03, len(base_freqs))
        gain, noise = rng.uniform(0.8, 1.2), rng.uniform(10, 25)
        for zone, (cx, cy) in enumerate(centers):
            for _ in range(n_per_zone):
                p = np.array([cx, cy]) + rng.uniform(-0.25, 0.25, 2) * [lx / gx, ly / gy]
                force = gain * rng.lognormal(0, 0.3)
                weights = np.array(
                    [abs(np.sin(m * np.pi * p[0] / lx) * np.sin(n * np.pi * p[1] / ly)) for m, n in modes]
                )
                images = [
                    (p, 1.0),
                    ((-p[0], p[1]), 0.5),
                    ((2 * lx - p[0], p[1]), 0.5),
                    ((p[0], -p[1]), 0.5),
                    ((p[0], 2 * ly - p[1]), 0.5),
                ]
                for b, pos in boards.items():
                    x = rng.normal(0, noise, AUDIO_LEN)
                    for src, refl in images:
                        d = np.hypot(*(np.asarray(src) - pos)) + 0.02
                        for f, w in zip(freqs, weights):
                            tt = t_audio - (PRE / FS + d / (300 + 0.1 * f))  # higher frequencies travel faster
                            env = np.where(tt >= 0, np.exp(-tt / (0.004 + 0.002 * rng.random())), 0.0)
                            amp = 4000 * force * refl * w / np.sqrt(d) * np.exp(-f * d / 4000)
                            x += amp * env * np.sin(2 * np.pi * f * tt)
                    out[f"audio_{b}"].append(np.clip(x, -32768, 32767).astype(np.int16))
                    d = np.hypot(*(p - pos)) + 0.05
                    u = (p - pos) / d
                    decay = np.exp(-np.maximum(t_imu - 0.01, 0) / 0.02) * (t_imu >= 0.01)
                    wobble = force / d * decay * np.sin(2 * np.pi * 45 * t_imu)
                    imu = np.stack(
                        [
                            0.1 * u[0] * wobble,
                            0.1 * u[1] * wobble,
                            wobble,
                            u[1] * wobble,
                            -u[0] * wobble,
                            0.05 * wobble,
                        ],
                        axis=1,
                    )
                    out[f"imu_{b}"].append(imu + rng.normal(0, 0.03, imu.shape))
                out["y"].append(zone)
                out["group"].append(f"S{s + 1}")
    raw = {k: np.asarray(v) for k, v in out.items()}
    assert raw["audio_A"].shape[1:] == (AUDIO_LEN,) and raw["imu_A"].shape[1:] == (IMU_LEN, IMU_AXES)
    return raw, labels
