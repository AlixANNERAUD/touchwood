"""Does a rejection threshold from one recording session work on another session?

    uv run python scripts/rejection_transfer.py within-s1 within-s2 test-s1 test-s2 --output results/rejection-transfer

The input folders hold result files of `sweep.py --save-scores` (or of `standardised_scores.py`):
- cross-validation results of one session alone (`--data` with one session), for each session;
- held-out results (`--test-session`), for each session. The training data are the other session.

For each configuration and direction, the threshold on the confidence comes from the out-of-fold scores of the
training session. It rejects a target share of the items there. The same threshold then applies to the held-out
session. An item is one single tap, or one pair (the two taps of one double tap, mean of the probabilities).
The confidence of an item is its highest class probability. The items of all seeds are pooled.

Populations: `all` items, and the items `outside` the dead band (more than 10 cm from each internal border of the
4 x 2 zones). Each population has its own threshold. For `outside`, the output also gives the share of band items
that the threshold rejects, and the share of band items that it keeps with a wrong zone.

Files written to `--output`: `report.md`, `thresholds.csv`, `calibration.csv` and `coverage.png`.
"""

import argparse
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

import double_tap_analysis as D

ZONES = (4, 2)
X_BORDERS, Y_BORDERS = (40, 80, 120), (40,)  # centimetres, internal borders of the 4 x 2 zones
BAND = 10  # centimetres, half-width of the dead band
TARGETS = (0.05, 0.10, 0.20)
ECE_BINS = 10
LEVELS = ("pair", "tap")
POPULATIONS = ("all", "outside")
POPULATION_TITLES = {"all": "all", "outside": "outside the band"}
POINT = re.compile(r"p(\d+)_(\d+)")
# Fixed colour for each model, the first slots of the palette of `double_tap_analysis.py`.
COLOURS = {"rf": "#257de0", "logreg": "#f47230", "cnn": "#00b894"}


def border_distance(point: str) -> float:
    """Distance in centimetres from tap point `p<column>_<row>` to the nearest internal zone border."""
    column, row = (int(value) for value in POINT.fullmatch(point).groups())
    x, y = 5 + 10 * column, 5 + 10 * row
    return min(*(abs(x - border) for border in X_BORDERS), *(abs(y - border) for border in Y_BORDERS))


@dataclass
class Items:
    """The taps or pairs of one set of units."""

    confidence: np.ndarray  # highest class probability
    correct: np.ndarray  # bool
    outside: np.ndarray  # bool: outside the dead band

    def population(self, name: str) -> "Items":
        keep = np.ones(len(self.confidence), dtype=bool) if name == "all" else self.outside
        return Items(self.confidence[keep], self.correct[keep], self.outside[keep])


def collect_items(units: list[D.UnitScores], level: str) -> Items:
    confidence, correct, outside = [], [], []
    for unit in units:
        probabilities = unit.probabilities
        if level == "pair":
            pairs = D.find_pairs(unit)
            probabilities = probabilities[pairs].mean(axis=1)
            rows = pairs[:, 0]
        else:
            rows = np.arange(len(unit.zone))
        confidence.append(probabilities.max(axis=1))
        correct.append(probabilities.argmax(axis=1) == unit.zone[rows])
        outside.append(np.array([border_distance(point) > BAND for point in unit.point[rows]], dtype=bool))
    return Items(np.concatenate(confidence), np.concatenate(correct), np.concatenate(outside))


def threshold_for(confidence: np.ndarray, rejection: float) -> float:
    """The threshold that rejects the share `rejection` of these items. An item below it is rejected."""
    return float(np.quantile(confidence, rejection))


def kept_accuracy(items: Items, threshold: float) -> tuple[float, float]:
    """Share of rejected items, and accuracy of the kept items."""
    kept = items.confidence >= threshold
    accuracy = float(items.correct[kept].mean()) if kept.any() else float("nan")
    return float((~kept).mean()), accuracy


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = ECE_BINS) -> float:
    """Mean difference between confidence and accuracy over bins of equal width, weighted by the bin size."""
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    gaps = np.bincount(index, weights=correct - confidence, minlength=bins)
    return float(np.abs(gaps).sum() / len(confidence))


def area_under_curve(items: Items) -> float:
    """Area under the ROC curve of the confidence for correct against wrong items. NaN without both kinds."""
    if not 0 < items.correct.sum() < len(items.correct):
        return float("nan")
    return float(roc_auc_score(items.correct, items.confidence))


# --------------------------------------------------------------------------- reading


@dataclass
class Direction:
    """The units of one configuration for one training session and one held-out session."""

    configuration: str
    model: str
    source: str
    target: str
    source_units: list  # cross-validation of the training session alone
    held_out_units: list
    target_units: list  # cross-validation of the held-out session alone (reference)


def read_directions(folders: list[Path]) -> list[Direction]:
    """Match the held-out results with the cross-validation results of each session.

    Raises `ValueError` if a cross-validation result tests more than one session (the model then trained on
    the held-out session too), if two folders give the same results, or if a session has no cross-validation.
    """
    within, held_out = {}, {}
    for folder in folders:
        units, without, unreadable = D.read_scores([folder])
        if without or unreadable:
            raise ValueError(f"{folder}: {without} result files without scores, {unreadable} unreadable")
        if not units:
            raise ValueError(f"no result file with scores in {folder}")
        groups = defaultdict(list)
        for unit in units:
            if unit.scores.shape[1] != ZONES[0] * ZONES[1]:
                raise ValueError(f"{folder}: the zone grid is not {ZONES[0]}x{ZONES[1]}")
            if unit.test_session:
                groups[True, unit.configuration, unit.test_session].append(unit)
                continue
            sessions = np.unique(unit.session)
            if len(sessions) != 1 or unit.test_condition:
                raise ValueError(f"{folder}: a cross-validation result must contain one session, not {list(sessions)}")
            groups[False, unit.configuration, str(sessions[0])].append(unit)
        for (is_held_out, configuration, session), members in groups.items():
            store = held_out if is_held_out else within
            if (configuration, session) in store:
                raise ValueError(f"{folder}: second set of results for {configuration}, session {session}")
            store[configuration, session] = members

    directions = []
    for (configuration, target), members in sorted(held_out.items()):
        sources = [session for name, session in within if name == configuration and session != target]
        if len(sources) != 1 or (configuration, target) not in within:
            raise ValueError(f"{configuration}: need one cross-validation result for each of the two sessions")
        directions.append(
            Direction(
                configuration,
                members[0].model,
                sources[0],
                target,
                within[configuration, sources[0]],
                members,
                within[configuration, target],
            )
        )
    if not directions:
        raise ValueError("no held-out result (sweep.py --test-session) in the folders")
    return directions


# --------------------------------------------------------------------------- tables


def tables(directions: list[Direction]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per direction, level, population and target; one calibration row without the target."""
    thresholds, calibration = [], []
    for direction in directions:
        key = {
            "configuration": direction.configuration,
            "model": direction.model,
            "source": direction.source,
            "target": direction.target,
        }
        for level in LEVELS:
            source = collect_items(direction.source_units, level)
            held_out = collect_items(direction.held_out_units, level)
            reference = collect_items(direction.target_units, level)
            for name in POPULATIONS:
                train, test, own = (items.population(name) for items in (source, held_out, reference))
                if not len(train.confidence) or not len(test.confidence):
                    continue
                errors = {
                    "source_ece": expected_calibration_error(train.confidence, train.correct),
                    "ece": expected_calibration_error(test.confidence, test.correct),
                    "target_ece": expected_calibration_error(own.confidence, own.correct),
                }
                calibration.append(
                    {
                        **key,
                        "level": level,
                        "population": name,
                        "items": len(test.confidence),
                        "source_accuracy": float(train.correct.mean()),
                        "source_confidence": float(train.confidence.mean()),
                        "accuracy": float(test.correct.mean()),
                        "confidence": float(test.confidence.mean()),
                        "target_accuracy": float(own.correct.mean()),
                        **errors,
                        "auroc": area_under_curve(test),
                        "target_auroc": area_under_curve(own),
                    }
                )
                for target in TARGETS:
                    threshold = threshold_for(train.confidence, target)
                    source_rejection, source_accuracy = kept_accuracy(train, threshold)
                    rejection, accuracy = kept_accuracy(test, threshold)
                    # The quantile of the held-out confidences uses no label for all pairs: a device can compute it.
                    # The pairs outside the band are selected by their true point, so this case uses labels.
                    own_rejection, own_accuracy = kept_accuracy(test, threshold_for(test.confidence, target))
                    row = {
                        **key,
                        "level": level,
                        "population": name,
                        "target_rejection": target,
                        "threshold": threshold,
                        "source_rejection": source_rejection,
                        "source_accuracy": source_accuracy,
                        "rejection": rejection,
                        "accuracy": accuracy,
                        "own_quantile_rejection": own_rejection,
                        "own_quantile_accuracy": own_accuracy,
                    }
                    band = ~held_out.outside
                    if name == "outside" and band.any():
                        kept = held_out.confidence[band] >= threshold
                        row["band_rejected"] = float((~kept).mean())
                        row["band_wrong"] = float((kept & ~held_out.correct[band]).mean())
                    thresholds.append(row)
    return pd.DataFrame(thresholds), pd.DataFrame(calibration)


def percent(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{100 * value:.1f}"


def render(thresholds: pd.DataFrame, calibration: pd.DataFrame, folders: list[Path], note: str) -> str:
    out = [
        "# Confidence rejection on another session",
        "",
        f"Result folders: {', '.join(Path(folder).name for folder in folders)}. {note}".strip(),
        "",
        (
            "All values are percentages. The threshold comes from the out-of-fold scores of the training session. "
            "See the header of `scripts/rejection_transfer.py` for the definitions."
        ),
        "",
        "## Calibration",
        "",
        (
            "No rejection. `training` is the cross-validation of the training session (out-of-fold), `held-out` is "
            "the held-out session, and `in session` is the cross-validation of the held-out session alone. `ECE` is "
            "the expected calibration error. `AUROC` is the area under the receiver operating characteristic curve "
            "of the confidence for correct against wrong items."
        ),
        "",
    ]
    header = ["model", "test session", "items", "accuracy training", "accuracy held-out", "accuracy in session"]
    header += [
        "mean confidence",
        "ECE training",
        "ECE held-out",
        "ECE in session",
        "AUROC held-out",
        "AUROC in session",
    ]
    for level in LEVELS:
        rows = [
            [
                row.model,
                row.target,
                f"{POPULATION_TITLES[row.population]} ({row['items']})",
                *(
                    percent(row[column])
                    for column in (
                        "source_accuracy",
                        "accuracy",
                        "target_accuracy",
                        "confidence",
                        "source_ece",
                        "ece",
                        "target_ece",
                        "auroc",
                        "target_auroc",
                    )
                ),
            ]
            for _, row in calibration[calibration.level == level].iterrows()
        ]
        out += [f"### {level.capitalize()}s", ""]
        out += D.markdown_table(header, rows)
    out += [
        "## Threshold from the training session",
        "",
        (
            "`expected` is the accuracy of the kept items in the training session. `real rejection` and `accuracy` "
            "are on the held-out session. `own quantile` is the accuracy when the threshold rejects the target share "
            "of the held-out confidences instead (no labels needed)."
        ),
        "",
    ]
    header = ["model", "test session", "population", "target", "real rejection", "accuracy", "expected", "own quantile"]
    for level in LEVELS:
        rows = [
            [
                row.model,
                row.target,
                POPULATION_TITLES[row.population],
                *(
                    percent(row[column])
                    for column in (
                        "target_rejection",
                        "rejection",
                        "accuracy",
                        "source_accuracy",
                        "own_quantile_accuracy",
                    )
                ),
            ]
            for _, row in thresholds[thresholds.level == level].iterrows()
        ]
        out += [f"### {level.capitalize()}s", ""]
        out += D.markdown_table(header, rows)
    band = thresholds[(thresholds.level == "pair") & (thresholds.population == "outside")]
    if "band_rejected" in band:
        out += [
            "## Pairs in the dead band",
            "",
            "The threshold of the pairs outside the band, applied to the band pairs of the held-out session.",
            "",
        ]
        rows = [
            [
                row.model,
                row.target,
                *(percent(row[column]) for column in ("target_rejection", "band_rejected", "band_wrong")),
            ]
            for _, row in band.iterrows()
        ]
        out += D.markdown_table(["model", "test session", "target", "band pairs rejected", "with a wrong zone"], rows)
    out += ["![accuracy against coverage on the held-out session](coverage.png)", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- figure


def draw_figure(directions: list[Direction], thresholds: pd.DataFrame, path: Path, note: str) -> None:
    """Accuracy against coverage of the pairs: one column per held-out session, one row per population."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#191919", "#666666", "#e7e7e7", "#ffffff"
    targets = sorted({direction.target for direction in directions})
    figure, axes = plt.subplots(
        len(POPULATIONS),
        len(targets),
        figsize=(4.6 * len(targets), 7.0),
        sharex=True,
        sharey=True,
        squeeze=False,
        facecolor=surface,
    )
    for direction in directions:
        column = targets.index(direction.target)
        colour = COLOURS.get(direction.model, muted)
        held_out = collect_items(direction.held_out_units, "pair")
        source = collect_items(direction.source_units, "pair")
        for row, name in enumerate(POPULATIONS):
            axis = axes[row, column]
            for items, style, width, suffix in (
                (held_out, "-", 2.0, "held-out session"),
                (source, ":", 1.4, "training session, out-of-fold"),
            ):
                selected = items.population(name)
                coverage, accuracy = D.curve_points(selected.confidence, selected.correct)
                axis.plot(
                    100 * coverage,
                    100 * accuracy,
                    color=colour,
                    linestyle=style,
                    linewidth=width,
                    label=f"{direction.model}, {suffix}",
                )
            points = thresholds[
                (thresholds.configuration == direction.configuration)
                & (thresholds.target == direction.target)
                & (thresholds.level == "pair")
                & (thresholds.population == name)
            ]
            axis.plot(
                100 * (1 - points.rejection),
                100 * points.accuracy,
                linestyle="none",
                marker="o",
                markersize=8,
                markerfacecolor=colour,
                markeredgecolor=surface,
                markeredgewidth=1.5,
            )
            axis.set_title(f"test {direction.target}, {POPULATION_TITLES[name]}", fontsize=10, color=ink)
    for axis in axes.flat:
        axis.set_xlim(101, 0)  # some thresholds reject almost every pair of the held-out session
        axis.set_ylim(20, 102)
        axis.grid(color=grid, linewidth=0.8)
        axis.tick_params(colors=muted)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color("#c2c2c2")
    for axis in axes[-1]:
        axis.set_xlabel("coverage: pairs kept (%)", color=ink)
    for axis in axes[:, 0]:
        axis.set_ylabel("accuracy of the kept pairs (%)", color=ink)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=ink)
    title = "Double tap: dots are the thresholds for 5, 10 and 20 % rejection on the training session"
    figure.suptitle(f"{title}\n{note}".strip(), fontsize=10, color=ink)
    figure.tight_layout(rect=(0, 0.08, 1, 0.98))
    figure.savefig(path, dpi=150, facecolor=surface)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="result folders with test scores")
    parser.add_argument("--output", type=Path, required=True, help="folder of the report")
    parser.add_argument("--note", default="", help="one sentence that describes the runs, for the report and figure")
    arguments = parser.parse_args(argv)
    try:
        directions = read_directions(arguments.folders)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    thresholds, calibration = tables(directions)
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    thresholds.to_csv(output / "thresholds.csv", index=False)
    calibration.to_csv(output / "calibration.csv", index=False)
    (output / "report.md").write_text(render(thresholds, calibration, arguments.folders, arguments.note))
    draw_figure(directions, thresholds, output / "coverage.png", arguments.note)
    print(f"report in {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
