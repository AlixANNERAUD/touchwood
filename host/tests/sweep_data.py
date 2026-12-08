"""Small synthetic datasets for the tests of the sweep. The taps carry a weak signal of their position."""

import os

import numpy as np

from touchwood import sweep
from touchwood.sweep import AUGMENT_AUDIO_SHIFT_SAMPLES, AUGMENT_IMU_SHIFT_SAMPLES, POINT_GRID, Dataset, build_grid


def make_dataset(
    seed: int = 0,
    taps_per_point: int = 2,
    boards: tuple[str, ...] = ("A", "B"),
    imu: bool = True,
    times: bool = True,
    missing_time: float = 0.0,
    sessions: tuple[str, ...] = (),
    conditions: tuple[str, ...] = (),
) -> Dataset:
    """Make one take per condition, or one per session if only sessions are given."""
    from touchwood.model import AUDIO_LEN, IMU_AXES, IMU_LEN

    generator = np.random.default_rng(seed)
    columns, rows = POINT_GRID
    labels = sorted(f"p{c:02d}_{r:02d}" for r in range(rows) for c in range(columns))
    point = np.repeat(np.arange(len(labels)), taps_per_point)
    taps_in_session = len(point)
    if conditions and not sessions:
        sessions = ("synthetic",) * len(conditions)
    point = np.tile(point, len(sessions) or 1)
    column = np.array([int(labels[p][1:3]) for p in point])
    row = np.array([int(labels[p][4:6]) for p in point])
    n = len(point)
    t = np.arange(AUDIO_LEN) / 16_000
    raw = {"y": point}
    if sessions:
        raw["group"] = np.repeat(sessions, taps_in_session)
    if conditions:
        raw["condition"] = np.repeat(conditions, taps_in_session)
        raw["take_label"] = np.full(n, "continuous")
        raw["take_stamp"] = np.repeat(np.arange(len(conditions)).astype(str), taps_in_session)
        raw["confidence"] = np.tile(
            np.resize(["high", "medium", "high", "low", "ungraded", "high"], taps_in_session), len(conditions)
        )
        pair = np.repeat(np.arange(len(labels)) * 2, 2) if taps_per_point == 2 else np.full(taps_in_session, -1)
        raw["tap_pair"] = np.tile(pair, len(conditions))
    for i, b in enumerate(boards):
        frequency = 400 + 150 * (column + i)[:, None]
        raw[f"audio_{b}"] = 800 * np.sin(2 * np.pi * frequency * t) * np.exp(-t * 300) * (1 + row[:, None] / 4)
        raw[f"audio_{b}"] += generator.normal(0, 60, (n, AUDIO_LEN))
        if imu:
            raw[f"imu_{b}"] = generator.normal(0, 1, (n, IMU_LEN, IMU_AXES)) * (1 + column[:, None, None] / 8)
        if times:
            raw[f"t_{b}"] = 2.0 * np.round((column * (i + 1) + generator.normal(0, 1, n)) / 2.0)
            raw[f"t_{b}"][generator.random(n) < missing_time] = np.nan
    return Dataset(raw, labels, source="test")


def configurations_of(dataset: Dataset, zones, models, quick: bool = False, **options):
    """The configurations of `build_grid`, without the report of what was left out."""
    return build_grid(dataset, zones, models, quick, **options).configurations


def margined(dataset, audio_margin=AUGMENT_AUDIO_SHIFT_SAMPLES, imu_margin=AUGMENT_IMU_SHIFT_SAMPLES):
    """The same taps with a margin of other samples around each window, as `load_raw` returns them."""
    generator = np.random.default_rng(5)
    raw = dict(dataset.raw)
    for key in [k for k in raw if k.startswith(("audio_", "imu_"))]:
        margin = audio_margin if key.startswith("audio_") else imu_margin
        windows = np.asarray(raw[key])
        side = (len(windows), margin, *windows.shape[2:])
        raw[key] = np.concatenate([generator.normal(0, 50, side), windows, generator.normal(0, 50, side)], axis=1)
    return Dataset(raw, dataset.labels, source="test")


def record_worker_process(unit):
    """Write the process ID in place of fitting a model."""
    sweep.write_result(
        unit.path(sweep._WORKER.output), {"accuracy": 1.0, "confusion_matrix": [[1]], "process_id": os.getpid()}
    )
    return unit.key, 0.0, None
