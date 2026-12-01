"""Small synthetic datasets for the tests of the sweep. The taps carry a weak signal of their position."""

import numpy as np

from touchwood.model import AUDIO_LEN, IMU_AXES, IMU_LEN
from touchwood.sweep import POINT_GRID, Dataset, build_grid


def make_dataset(
    seed: int = 0,
    taps_per_point: int = 2,
    boards: tuple[str, ...] = ("A", "B"),
    imu: bool = True,
    times: bool = True,
    missing_time: float = 0.0,
) -> Dataset:
    """16 x 8 tap points, `taps_per_point` taps each, in the format of `touchwood.sweep.load_raw`."""
    generator = np.random.default_rng(seed)
    columns, rows = POINT_GRID
    labels = sorted(f"p{c:02d}_{r:02d}" for r in range(rows) for c in range(columns))
    point = np.repeat(np.arange(len(labels)), taps_per_point)
    column = np.array([int(labels[p][1:3]) for p in point])
    row = np.array([int(labels[p][4:6]) for p in point])
    n = len(point)
    t = np.arange(AUDIO_LEN) / 16_000
    raw = {"y": point}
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
