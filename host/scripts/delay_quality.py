"""Compare the delay between boards from onsets and from cross-correlation, on one recorded session.

    uv run python scripts/delay_quality.py --data data/raw --session 20261208_table1_s2 \\
        --condition knuckle --condition-alias finger=knuckle --output ~/results/delays

The script needs a session whose boards share one clock (USB start-of-frame synchronisation).
For every pair of boards it computes, for each tap:

- the onset delay: the onset time of the second board minus the onset time of the first board
  (`t_<board>` of `touchwood.dataset`);
- the cross-correlation delays of `touchwood.delays`: `phat` (generalised cross-correlation with
  phase transform), `xcorr` (plain cross-correlation) and `envelope` (cross-correlation of the
  envelopes), each with a sub-sample parabolic peak. Each method runs on the whole 50 ms window and on a
  short crop around the first arrival, and for several frequency bands.

It then measures how well each delay can tell the tap points apart. A delay is useful when the taps of
one point give the same value (small within-point spread) and the points give different values (large
between-point spread):

- within: standard deviation of the delay over the taps of the same point, pooled over the points;
- robust within: the same with the median absolute deviation (scaled by 1.4826), which ignores the
  gross errors that dominate the standard deviation;
- gross: share of taps that are more than 0.5 ms from the median of their point;
- between: standard deviation of the point means over the points;
- ratio: between divided by within, and robust ratio: between divided by robust within;
- corr: Pearson correlation of the delay with the difference of the distances from the tap point to the
  two boards (the board positions of host/DATASET.md);
- ambiguous: share of taps whose second correlation peak is at least 0.8 of the first one.

The continuous takes (`sequence_*`, labelled with refined fractional-sample onsets) and the guided
takes (onsets from the energy detector, 2 ms steps) are reported apart, because their onset delays
have different errors.

Result on session 20261208_table1_s2 (1498 knuckle taps of the continuous takes, mean over the 6
pairs): the onset delays have a robust within-point spread of 0.076 ms, a ratio of 10.7, a correlation
of 0.91 and 1.6 % gross errors. The best cross-correlation (plain, cropped) has 0.143 ms, a ratio of
7.5, a correlation of 0.60 and 31 % gross errors. The phase transform is the worst. The plate is
dispersive, the signal has almost no energy above 2 kHz, and the correlation has ambiguous peaks. The
sweep therefore does not use these delays. See `touchwood.delays`.

Output (to stdout and to --output): `delay_quality.md`, `delay_quality.csv` and one figure per method
for the pairs of --figure-pairs: the mean delay of each tap point on the 16 x 8 grid, and the
within-point spread. --output is required and must be outside the repository.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from touchwood.dataset import load_recordings
from touchwood.delays import BOARD_POSITIONS_CM, correlation_delays, max_delay_ms

POINT_PITCH_CM = 10.0
GROSS_ERROR_MS = 0.5
FULL_BAND = (100.0, 8000.0)  # the whole audio band, for the comparison of bands
BANDS = {
    "100-8000": FULL_BAND,
    "300-7000": (300.0, 7000.0),
    "300-2500": (300.0, 2500.0),
    "500-1500": (500.0, 1500.0),
    "1000-2500": (1000.0, 2500.0),
}
CROPS = {"full": None, "1.5+8ms": (1.5, 8.0)}  # (milliseconds before the earlier onset, length)

DATA: dict = {}  # shared with the worker processes (fork)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/raw"), help="folder with the session folders")
    parser.add_argument("--session", default="20261208_table1_s2")
    parser.add_argument("--condition", default="knuckle", help="tap condition to keep, after the aliases")
    parser.add_argument(
        "--condition-alias",
        action="append",
        default=[],
        metavar="SOURCE=TARGET",
        help="rename a recorded condition (a source that the session does not have is ignored)",
    )
    parser.add_argument("--boards", default="A,B,C,D")
    parser.add_argument("--speed", type=float, default=300.0, help="lowest wave speed of the lag search, m/s")
    parser.add_argument("--figure-pairs", default="AB,CD", help="comma-separated pairs for the figures")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="folder for the report, the CSV file and the figures (outside the repository)",
    )
    arguments = parser.parse_args()
    repository = Path(__file__).resolve().parents[2]
    if arguments.output.resolve().is_relative_to(repository):
        parser.error(f"--output must be outside the repository {repository}: the results are not versioned")
    return arguments


def load_taps(arguments: argparse.Namespace) -> dict:
    """Taps of the selected condition, with the windows, the shared times and the point positions."""
    boards = tuple(arguments.boards.split(","))
    raw, labels = load_recordings(arguments.data, session=arguments.session, boards=boards)
    aliases = dict(item.split("=", 1) for item in arguments.condition_alias)
    condition = np.asarray([aliases.get(name, name) for name in raw["condition"]])
    keep = condition == arguments.condition
    if not keep.any():
        raise SystemExit(f"no taps with condition {arguments.condition!r}; found: {sorted(set(condition))}")
    columns = np.asarray([int(label[1:].split("_")[0]) for label in labels])
    rows = np.asarray([int(label[1:].split("_")[1]) for label in labels])
    point = raw["y"][keep]
    data = {
        "boards": boards,
        "point": point,
        "x": (POINT_PITCH_CM / 2 + POINT_PITCH_CM * columns)[point],
        "y": (POINT_PITCH_CM / 2 + POINT_PITCH_CM * rows)[point],
        "column": columns[point],
        "row": rows[point],
        "continuous": np.asarray([label.startswith("sequence") for label in raw["take_label"][keep]]),
    }
    if not np.isfinite(raw[f"ws_{boards[0]}"][keep]).all():
        raise SystemExit("some taps have no shared clock (no USB sync frames): the correlation delays need it")
    for board in boards:
        data[f"audio_{board}"] = raw[f"audio_{board}"][keep]
        data[f"t_{board}"] = raw[f"t_{board}"][keep]
        data[f"ws_{board}"] = raw[f"ws_{board}"][keep]
    return data


def distance_difference(first: str, second: str) -> np.ndarray:
    """Distance from each tap point to the second board minus the distance to the first, in metres."""

    def distance(board: str) -> np.ndarray:
        bx, by = BOARD_POSITIONS_CM[board]
        return np.hypot(DATA["x"] - bx, DATA["y"] - by) / 100.0

    return distance(second) - distance(first)


def compute(job: tuple) -> tuple[tuple, dict]:
    """Delays of every pair for one configuration (method, band name, crop name)."""
    method, band_name, crop_name, speed = job
    out = {}
    for first, second in itertools.combinations(DATA["boards"], 2):
        if method == "onset":
            out[first + second] = (DATA[f"t_{second}"] - DATA[f"t_{first}"], np.zeros(len(DATA["point"]), dtype=bool))
            continue
        result = correlation_delays(
            DATA[f"audio_{first}"],
            DATA[f"audio_{second}"],
            DATA[f"ws_{first}"],
            DATA[f"ws_{second}"],
            max_delay_ms(first, second, speed),
            method=method,
            band=BANDS[band_name],
            crop=CROPS[crop_name],
        )
        out[first + second] = (result.delay_ms, result.ambiguous())
    return job, out


def spread_statistics(delay: np.ndarray, point: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Within-point and between-point spread of a delay over the taps selected by `mask`."""
    use = mask & np.isfinite(delay)
    squares, degrees, deviations, means = 0.0, 0, [], []
    for value in np.unique(point[use]):
        taps = delay[use & (point == value)]
        if len(taps) < 2:
            continue
        squares += float(((taps - taps.mean()) ** 2).sum())
        degrees += len(taps) - 1
        deviations.extend(taps - np.median(taps))
        means.append(taps.mean())
    within = float(np.sqrt(squares / degrees))
    robust = 1.4826 * float(np.median(np.abs(deviations)))
    between = float(np.std(means))
    return {
        "within_ms": within,
        "robust_within_ms": robust,
        "between_ms": between,
        "ratio": between / within,
        "robust_ratio": between / robust,
        "gross": float(np.mean(np.abs(deviations) > GROSS_ERROR_MS)),
        "taps": int(use.sum()),
    }


def evaluate(delays: dict, ambiguous: dict, pair: str, mask: np.ndarray) -> dict[str, float]:
    delay = delays[pair]
    stats = spread_statistics(delay, DATA["point"], mask)
    use = mask & np.isfinite(delay)
    difference = distance_difference(pair[0], pair[1])
    stats["corr"] = float(np.corrcoef(delay[use], difference[use])[0, 1])
    stats["ambiguous"] = float(ambiguous[pair][use].mean())
    return stats


def name_of(job: tuple) -> str:
    method, band, crop, _ = job
    return "onset" if method == "onset" else f"{method} {band} Hz {crop}"


def heat_map(axis, values: np.ndarray, title: str, cmap: str, boards: tuple[str, str], centre: bool):
    """Value per tap point on the 16 x 8 grid, in table coordinates (far side at the top)."""
    grid = np.full((8, 16), np.nan)
    for column, row in itertools.product(range(16), range(8)):
        grid[row, column] = values[(DATA["column"] == column) & (DATA["row"] == row)][0]
    limit = np.nanmax(np.abs(grid)) if centre else None
    image = axis.imshow(
        grid,
        extent=(0, 160, 80, 0),
        cmap=cmap,
        vmin=-limit if centre else 0,
        vmax=limit,
        aspect="equal",
    )
    for board in boards:
        bx, by = BOARD_POSITIONS_CM[board]
        axis.plot(bx, by, "o", color="black", markersize=9, markerfacecolor="none", markeredgewidth=1.5)
        axis.annotate(board, (bx, by), xytext=(6, -6), textcoords="offset points", fontsize=11, weight="bold")
    axis.set_title(title, fontsize=10)
    axis.set_xlabel("x (cm)")
    axis.set_ylabel("y (cm)")
    axis.grid(False)
    return image


def point_values(delay: np.ndarray, function) -> np.ndarray:
    """One value per tap (the value of its point), from the delays of the taps of the point."""
    out = np.full(len(delay), np.nan)
    for value in np.unique(DATA["point"]):
        taps = DATA["point"] == value
        finite = delay[taps][np.isfinite(delay[taps])]
        if len(finite) > 1:
            out[taps] = function(finite)
    return out


def draw_figure(job: tuple, delays: dict, pair: str, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    boards = (pair[0], pair[1])
    mean = point_values(delays[pair], np.mean)
    spread = point_values(delays[pair], lambda v: np.std(v, ddof=1))
    mean_image = heat_map(axes[0], mean, f"mean delay {pair[1]} minus {pair[0]} per point (ms)", "RdBu_r", boards, True)
    spread_image = heat_map(axes[1], spread, "within-point standard deviation (ms)", "Blues", boards, False)
    figure.colorbar(mean_image, ax=axes[0], shrink=0.8)
    figure.colorbar(spread_image, ax=axes[1], shrink=0.8)
    figure.suptitle(f"{name_of(job)}, pair {pair}", fontsize=12)
    figure.savefig(path, dpi=110)
    plt.close(figure)


def markdown_table(rows: list[dict], columns: list[tuple[str, str, str]]) -> str:
    header = "| " + " | ".join(title for title, _, _ in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(format(row[key], spec) for _, key, spec in columns) + " |" for row in rows]
    return "\n".join([header, rule, *body])


COLUMNS = [
    ("configuration", "name", ""),
    ("pair", "pair", ""),
    ("within (ms)", "within_ms", ".3f"),
    ("robust within (ms)", "robust_within_ms", ".3f"),
    ("gross", "gross", ".3f"),
    ("between (ms)", "between_ms", ".3f"),
    ("ratio", "ratio", ".2f"),
    ("robust ratio", "robust_ratio", ".1f"),
    ("corr", "corr", ".3f"),
    ("ambiguous", "ambiguous", ".3f"),
]


def main() -> None:
    arguments = parse_arguments()
    arguments.output.mkdir(parents=True, exist_ok=True)
    DATA.update(load_taps(arguments))
    pairs = ["".join(pair) for pair in itertools.combinations(DATA["boards"], 2)]
    jobs = [("onset", "-", "-", arguments.speed)]
    for method in ("phat", "xcorr", "envelope"):
        jobs += [(method, "300-7000", crop, arguments.speed) for crop in CROPS]
    for method in ("phat", "xcorr"):
        jobs += [(method, band, "1.5+8ms", arguments.speed) for band in BANDS if band != "300-7000"]
    with multiprocessing.get_context("fork").Pool(arguments.workers) as pool:
        results = dict(pool.map(compute, jobs))
    subsets = {
        "continuous takes": DATA["continuous"],
        "guided takes": ~DATA["continuous"],
        "all taps": np.ones_like(DATA["continuous"]),
    }
    records = []
    for job in jobs:
        delays = {pair: results[job][pair][0] for pair in pairs}
        ambiguous = {pair: results[job][pair][1] for pair in pairs}
        for subset, mask in subsets.items():
            for pair in pairs:
                records.append(
                    {"name": name_of(job), "subset": subset, "pair": pair, **evaluate(delays, ambiguous, pair, mask)}
                )
    with (arguments.output / "delay_quality.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    keys = ["within_ms", "robust_within_ms", "gross", "between_ms", "ratio", "robust_ratio", "corr", "ambiguous"]
    lines = [
        f"# Delay quality, session {arguments.session}, condition {arguments.condition}",
        "",
        (
            f"Taps: {len(DATA['point'])} ({int(DATA['continuous'].sum())} in continuous takes, "
            f"{int((~DATA['continuous']).sum())} in guided takes). Search bound: the distance between the two "
            f"boards divided by {arguments.speed:g} m/s. Interpolation: correlation on a grid 8 times finer than "
            "the samples, then a parabola through three points. Ambiguous: second peak at least 0.8 of the first."
        ),
        "",
    ]
    for subset in subsets:
        lines += [f"## Mean over the {len(pairs)} pairs, {subset}", ""]
        means = []
        for job in jobs:
            rows = [r for r in records if r["name"] == name_of(job) and r["subset"] == subset]
            means.append(
                {"name": name_of(job), "pair": "mean", **{k: float(np.mean([r[k] for r in rows])) for k in keys}}
            )
        lines += [markdown_table(means, COLUMNS), ""]
    interesting = [name_of(jobs[0])] + [
        name_of(job) for job in jobs[1:] if job[1] == "300-7000" and job[2] == "1.5+8ms"
    ]
    for subset in ("continuous takes", "all taps"):
        lines += [f"## Every pair, {subset}", ""]
        rows = [r for r in records if r["subset"] == subset and r["name"] in interesting]
        lines += [markdown_table(rows, COLUMNS), ""]
    report = "\n".join(lines)
    (arguments.output / "delay_quality.md").write_text(report)
    print(report)

    for job in [jobs[0], *[j for j in jobs[1:] if j[1] == "300-7000" and j[2] == "1.5+8ms"]]:
        delays = {pair: results[job][pair][0] for pair in pairs}
        for pair in arguments.figure_pairs.split(","):
            slug = name_of(job).replace(" ", "_").replace("+", "_")
            draw_figure(job, delays, pair, arguments.output / f"{slug}_{pair}.png")
    print(f"\nfigures and tables in {arguments.output}")


if __name__ == "__main__":
    main()
