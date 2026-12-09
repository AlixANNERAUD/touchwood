"""Compare ways to combine the two taps of a double tap, from result files written with `sweep.py --save-scores`.

    uv run python scripts/double_tap_analysis.py results/sweep --output results/double-tap
    uv run python scripts/double_tap_analysis.py results/node0 results/node1 --output results/double-tap

Files written to `--output` (default: `double_tap` in the first result folder):
- `report.md`: the tables described below;
- `accuracy_coverage.png`: accuracy against coverage of the best configuration of each model;
- `configurations.csv`: every number of the tables, one row per configuration.

A *pair* is the two taps of one double tap: two taps of the same take, tap point and `tap_pair` number that are
both in the test part of one unit. An *item* is one pair in one unit. A pair appears once for each seed, so the
accuracy is the share of correct items over all seeds and outer folds. A result file without scores is ignored
and counted in the report.

Fusions of the two taps (the class scores of each tap are probabilities, see below):
- `mean`: mean of the probabilities. It equals the double-tap accuracy of `sweep.py`, up to ties that the rounding
  of the scores creates, except for the linear SVM: the sweep averages its margins, and the analysis averages
  `softmax(margins)`;
- `product`: sum of the log probabilities. A probability below `PROBABILITY_FLOOR` counts as the floor, so
  one zero never decides alone (the files round the scores to 4 decimals);
- `max_confidence`: the class of the tap with the higher top probability;
- `temperature`: mean of the probabilities after temperature scaling (see `fold_temperatures`).

The linear SVM gives margins, not probabilities. Its scores pass through a softmax with temperature 1 for
the first three fusions, so these three numbers depend on the scale of the margins. The temperature fit
corrects this for `temperature`.

Rejection when the two taps disagree: a pair whose taps have different top classes asks for a third tap.
The third tap is another test tap of the same tap point and session in the same unit. The analysis does not
draw one: it takes the mean over every candidate. The candidate can come from any take of the session, so it is
less correlated with the pair than a real third tap, which a user taps right after the pair. The result is
optimistic. A point lies whole in one fold only when the folds group by point. When they group by tap
(the zone grid 16x8), a unit holds only some taps of a point, so a pair can have no candidate. The three
taps are fused by majority vote (a three-way tie goes to the mean fusion) or by the best fusion.
A pair without a candidate stays at two taps. "Best fusion" is the fusion with the highest two-tap accuracy of
the configuration. It is chosen on the test items, so it is an optimistic choice among four. An item without a
temperature (see `fold_temperatures`) uses the temperature 1 in the rejection tables.

Rejection on low confidence: the confidence of a pair is the top score of its fused scores (best fusion). The
table gives the accuracy of the accepted pairs when the threshold accepts at least 100, 95, 90 and 80 % of the
pairs. Equal scores are accepted together, so the real coverage can be higher. It is in brackets.

The row `best` of each table is the configuration with the highest single-tap accuracy on the pairs. This does
not depend on a fusion, but the choice uses the test items, so the row is optimistic. The row `mean of N` is the
unbiased comparison between models. Units of a held-out session or condition form their own configurations.
Result files of one analysis must use the same tap selection options.
"""

import argparse
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from touchwood import sweep as S

PROBABILITY_FLOOR = 1e-4  # the files round to 4 decimals, so a smaller value is a zero
FUSIONS = ("mean", "product", "max_confidence", "temperature")
COVERAGES = (1.0, 0.95, 0.90, 0.80)
TEMPERATURE_RANGE = (0.05, 20.0)
MAXIMUM_SERIES = 8  # categorical slots of the figure
SERIES_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


# --------------------------------------------------------------------------- reading


@dataclass
class UnitScores:
    """The test taps of one unit with their class scores. Row i of every array is one test tap."""

    configuration: str
    model: str
    seed: int
    fold: int | None
    kind: str
    scores: np.ndarray  # (taps, zones)
    zone: np.ndarray
    point: np.ndarray
    session: np.ndarray
    take_label: np.ndarray
    take_stamp: np.ndarray
    tap_pair: np.ndarray
    test_session: str = ""  # the held-out session or condition of the unit, if any
    test_condition: str = ""

    @property
    def label(self) -> str:
        """The configuration, with the held-out session or condition. Units with one label share a test set."""
        if self.test_session:
            return f"{self.configuration} (test session {self.test_session})"
        if self.test_condition:
            return f"{self.configuration} (test condition {self.test_condition})"
        return self.configuration

    @property
    def probabilities(self) -> np.ndarray:
        """Probabilities in zone order. Margins pass through a softmax. Rows of probabilities sum to 1."""
        if self.kind == "decision_function":
            return softmax(self.scores, axis=1)
        return self.scores / self.scores.sum(axis=1, keepdims=True)


def holdout_of_unit(unit: str) -> tuple[str, str]:
    """The held-out session and condition in a unit key of `sweep.Unit.key` (empty strings for a fold unit).

    The result files do not store the held-out session or condition, so the unit key is the source.
    """
    name = unit.split("/", 1)[1]
    for kind in ("session", "condition"):
        marker = f"-test-{kind}-"
        if marker in name:
            held_out = unquote(name.split(marker, 1)[1])
            return (held_out, "") if kind == "session" else ("", held_out)
    return "", ""


def unit_from_result(result: dict) -> UnitScores | None:
    """The scores of a result, or None if the file has none."""
    stored = result.get("test_scores")
    if not stored or not stored["scores"]:
        return None
    configuration = result["unit"].split("/")[0]
    test_session, test_condition = holdout_of_unit(result["unit"])
    return UnitScores(
        configuration=configuration,
        model=result["configuration"]["model"],
        seed=result["seed"],
        fold=result["fold"],
        kind=stored["score_kind"],
        scores=np.asarray(stored["scores"], dtype=float),
        zone=np.asarray(stored["zone"], dtype=int),
        point=np.asarray(stored["point"], dtype=str),
        session=np.asarray(stored["session"], dtype=str),
        take_label=np.asarray(stored["take_label"], dtype=str),
        take_stamp=np.asarray(stored["take_stamp"], dtype=str),
        tap_pair=np.asarray(stored["tap_pair"], dtype=int),
        test_session=test_session,
        test_condition=test_condition,
    )


def read_scores(folders: list[Path]) -> tuple[list[UnitScores], int, int]:
    """The units with scores, the number of results without scores and the number of unreadable files.

    A unit that appears in several folders counts once (the last one wins). Raises `ValueError` if the files
    were written with different tap selection options (conditions, aliases, confidence): units of different
    selections have different test taps and must not be merged.
    """
    by_unit: dict[str, dict] = {}
    unreadable = 0
    first_path, expected = None, None
    for folder in folders:
        for path in sorted(Path(folder).glob("*/*.json")):
            result = S.read_result(path)
            if result is None:
                unreadable += 1
                continue
            selection = S.tap_selection_options(result.get("dataset", {}))
            if expected is None:
                first_path, expected = path, selection
            elif selection != expected:
                raise ValueError(
                    f"tap selection mismatch between {first_path} and {path}. Found {expected} and {selection}. "
                    "Analyse only results with the same condition and confidence options."
                )
            by_unit[result["unit"]] = result
    units, without = [], 0
    for result in by_unit.values():
        unit = unit_from_result(result)
        if unit is None:
            without += 1
        else:
            units.append(unit)
    return units, without, unreadable


# --------------------------------------------------------------------------- pairs and third taps


def find_pairs(unit: UnitScores) -> np.ndarray:
    """Rows of the complete pairs: shape (pairs, 2), the earlier tap first.

    A pair is two rows with the same session, take, tap point and `tap_pair` number (not -1).
    """
    members = defaultdict(list)
    for row in np.flatnonzero(unit.tap_pair >= 0):
        key = (unit.session[row], unit.take_label[row], unit.take_stamp[row], unit.tap_pair[row], unit.point[row])
        members[key].append(row)
    return np.asarray([rows for rows in members.values() if len(rows) == 2], dtype=int).reshape(-1, 2)


def third_tap_candidates(unit: UnitScores, pair: np.ndarray) -> np.ndarray:
    """Rows of the unit that can serve as the third tap of a pair: same tap point and session, not in the pair.

    The rows come from the test taps of the unit only: a tap of another point or a training tap is never a
    candidate.
    """
    same = (unit.point == unit.point[pair[0]]) & (unit.session == unit.session[pair[0]])
    same[pair] = False
    return np.flatnonzero(same)


# --------------------------------------------------------------------------- fusions


def log_floor(probabilities: np.ndarray) -> np.ndarray:
    """Natural log of the probabilities, with every value raised to `PROBABILITY_FLOOR` first."""
    return np.log(np.clip(probabilities, PROBABILITY_FLOOR, 1.0))


def fuse_mean(taps: np.ndarray) -> np.ndarray:
    """Mean of the probabilities. `taps` has shape (items, taps, zones)."""
    return taps.mean(axis=1)


def fuse_product(taps: np.ndarray) -> np.ndarray:
    """Normalised product of the probabilities (sum of the log probabilities, then a softmax)."""
    return softmax(log_floor(taps).sum(axis=1), axis=1)


def fuse_max_confidence(taps: np.ndarray) -> np.ndarray:
    """The probabilities of the tap with the highest top probability (the first tap on a tie)."""
    chosen = taps.max(axis=2).argmax(axis=1)
    return taps[np.arange(len(taps)), chosen]


def scale_temperature(taps: np.ndarray, temperature: np.ndarray | float) -> np.ndarray:
    """Probabilities after temperature scaling: a softmax of the log probabilities divided by the temperature.

    `temperature` is one value, or one value for each item of `taps`.
    """
    scale = np.asarray(temperature, dtype=float)
    if scale.ndim:
        scale = scale.reshape(-1, *([1] * (taps.ndim - 1)))
    return softmax(log_floor(taps) / scale, axis=-1)


def fuse(taps: np.ndarray, fusion: str, temperature: np.ndarray | float | None = None) -> np.ndarray:
    """Fused class scores, shape (items, zones). `temperature` is required for the `temperature` fusion."""
    if fusion == "mean":
        return fuse_mean(taps)
    if fusion == "product":
        return fuse_product(taps)
    if fusion == "max_confidence":
        return fuse_max_confidence(taps)
    if fusion == "temperature":
        return fuse_mean(scale_temperature(taps, temperature))
    raise ValueError(f"unknown fusion {fusion!r}")


def majority_vote(taps: np.ndarray) -> np.ndarray:
    """The class that most taps rank first. A tie goes to the class with the highest mean probability."""
    votes = np.zeros((len(taps), taps.shape[2]))
    for tap in range(taps.shape[1]):
        votes[np.arange(len(taps)), taps[:, tap].argmax(axis=1)] += 1
    # The mean is below 1 for every class, so it breaks a tie of votes and never changes a majority.
    return (votes + 0.5 * taps.mean(axis=1)).argmax(axis=1)


# --------------------------------------------------------------------------- temperature


def fit_temperature(probabilities: np.ndarray, truth: np.ndarray) -> float:
    """The temperature that minimises the log loss of the scaled probabilities. Uses only its arguments."""
    logits = log_floor(probabilities)
    rows = np.arange(len(truth))

    def loss(log_temperature: float) -> float:
        return float(-log_softmax(logits / math.exp(log_temperature), axis=1)[rows, truth].mean())

    low, high = (math.log(value) for value in TEMPERATURE_RANGE)
    return math.exp(minimize_scalar(loss, bounds=(low, high), method="bounded").x)


def fold_temperatures(units: list[UnitScores]) -> dict[tuple[int, int | None], float]:
    """The temperature of each unit of one configuration, keyed by (seed, fold).

    The temperature of a unit is fitted on the test taps and labels of the *other* outer folds of the same
    seed, never on its own test taps. The scores of these taps come from models that did not train on them,
    so they behave like the scores of new taps. The own fold is also left out because the model of the unit
    trained on the other folds: its scores on them would be too confident. A unit without another fold of
    its seed (a held-out session or condition, or one fold only) has no temperature (NaN). A unit of a held-out
    session or condition (`fold` is None) never serves as calibration data.
    """
    by_seed = defaultdict(list)
    for unit in units:
        by_seed[unit.seed].append(unit)
    temperatures = {}
    for seed, members in by_seed.items():
        for unit in members:
            others = [other for other in members if other is not unit and other.fold is not None]
            if not others or unit.fold is None:
                temperatures[seed, unit.fold] = math.nan
                continue
            probabilities = np.concatenate([other.probabilities for other in others])
            truth = np.concatenate([other.zone for other in others])
            temperatures[seed, unit.fold] = fit_temperature(probabilities, truth)
    return temperatures


# --------------------------------------------------------------------------- items of one configuration


@dataclass
class Items:
    """The pairs of one configuration over all its units."""

    taps: np.ndarray  # (items, 2, zones) probabilities
    truth: np.ndarray  # (items,)
    temperature: np.ndarray  # (items,) temperature of the unit, NaN if none
    thirds: list[np.ndarray]  # one array (candidates, zones) of probabilities for each item

    @property
    def usable_temperature(self) -> np.ndarray:
        """The temperature of each item, or 1 (no scaling) for an item without one."""
        return np.where(np.isfinite(self.temperature), self.temperature, 1.0)


def collect_items(units: list[UnitScores]) -> Items:
    temperatures = fold_temperatures(units)
    taps, truth, temperature, thirds = [], [], [], []
    for unit in units:
        probabilities = unit.probabilities
        for pair in find_pairs(unit):
            taps.append(probabilities[pair])
            truth.append(unit.zone[pair[0]])
            temperature.append(temperatures[unit.seed, unit.fold])
            thirds.append(probabilities[third_tap_candidates(unit, pair)])
    zones = units[0].scores.shape[1]
    return Items(
        np.asarray(taps).reshape(-1, 2, zones),
        np.asarray(truth, dtype=int),
        np.asarray(temperature, dtype=float),
        thirds,
    )


def top_class(scores: np.ndarray) -> np.ndarray:
    return scores.argmax(axis=1)


def fusion_accuracies(items: Items) -> dict[str, float]:
    """Accuracy of each fusion. The temperature fusion counts only the items that have a temperature."""
    accuracy = {}
    for fusion in FUSIONS:
        usable = np.isfinite(items.temperature) if fusion == "temperature" else np.ones(len(items.truth), dtype=bool)
        if not usable.any():
            accuracy[fusion] = math.nan
            continue
        fused = fuse(items.taps[usable], fusion, items.temperature[usable])
        accuracy[fusion] = float((top_class(fused) == items.truth[usable]).mean())
    return accuracy


def best_fusion(accuracy: dict[str, float]) -> str:
    return max(FUSIONS, key=lambda name: -1.0 if math.isnan(accuracy[name]) else accuracy[name])


def disagreement_metrics(items: Items, fusion: str) -> dict[str, float]:
    """Rejection when the two taps disagree. `fusion` is the best fusion of the configuration."""
    first, second = (top_class(items.taps[:, tap]) for tap in range(2))
    disagree = first != second
    two_taps = top_class(fuse(items.taps, fusion, items.usable_temperature)) == items.truth
    candidates = np.asarray([len(third) for third in items.thirds])
    asking = np.flatnonzero(disagree & (candidates > 0))
    result = {
        "pairs": len(items.truth),
        "disagree_share": float(disagree.mean()),
        "accuracy_agree": float((first == items.truth)[~disagree].mean()) if (~disagree).any() else math.nan,
        "accuracy_disagree": float(two_taps[disagree].mean()) if disagree.any() else math.nan,
        "no_third_tap": int((disagree & (candidates == 0)).sum()),
    }
    outcome = {"majority": two_taps.astype(float), "best_fusion": two_taps.astype(float)}
    if len(asking):
        owner = np.repeat(asking, candidates[asking])
        stacked = np.concatenate(
            [
                np.concatenate(
                    [np.repeat(items.taps[i][None], len(items.thirds[i]), axis=0), items.thirds[i][:, None]], 1
                )
                for i in asking
            ]
        )
        truth = items.truth[owner]
        decided = {
            "majority": majority_vote(stacked),
            "best_fusion": top_class(fuse(stacked, fusion, items.usable_temperature[owner])),
        }
        for name, classes in decided.items():
            correct = np.bincount(owner, weights=(classes == truth).astype(float), minlength=len(items.truth))
            outcome[name][asking] = correct[asking] / candidates[asking]
    result["accuracy_two_taps"] = float(two_taps.mean())
    result["accuracy_third_majority"] = float(outcome["majority"].mean())
    result["accuracy_third_best_fusion"] = float(outcome["best_fusion"].mean())
    result["expected_taps"] = 2.0 + float((disagree & (candidates > 0)).mean())
    return result


def confidence_curve(items: Items, fusion: str) -> tuple[np.ndarray, np.ndarray]:
    """Top fused score and correctness of every item. Used by the coverage table and figure."""
    fused = fuse(items.taps, fusion, items.usable_temperature)
    return fused.max(axis=1), top_class(fused) == items.truth


def coverage_table(confidence: np.ndarray, correct: np.ndarray) -> dict[float, tuple[float, float]]:
    """For each wanted coverage: (accuracy of the accepted items, real coverage).

    The threshold is the lowest top score that still gives at least the wanted coverage, so equal scores
    stay together.
    """
    ordered = np.sort(confidence)[::-1]
    table = {}
    for coverage in COVERAGES:
        threshold = ordered[max(math.ceil(coverage * len(ordered)) - 1, 0)]
        accepted = confidence >= threshold
        table[coverage] = (float(correct[accepted].mean()), float(accepted.mean()))
    return table


def curve_points(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and accuracy for every threshold, from the highest top score down."""
    order = np.argsort(-confidence, kind="stable")
    sorted_confidence = confidence[order]
    accepted = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    last_of_each_score = np.append(sorted_confidence[1:] != sorted_confidence[:-1], True)
    return (np.flatnonzero(last_of_each_score) + 1) / len(order), accepted[last_of_each_score]


# --------------------------------------------------------------------------- analysis of all configurations


@dataclass
class Analysis:
    row: dict
    coverage_curve: tuple[np.ndarray, np.ndarray]


def analyse_configuration(units: list[UnitScores]) -> Analysis | None:
    """All numbers of one configuration, or None if it has no pair."""
    items = collect_items(units)
    if not len(items.truth):
        return None
    accuracy = fusion_accuracies(items)
    best = best_fusion(accuracy)
    single = float((top_class(items.taps.reshape(-1, items.taps.shape[2])) == np.repeat(items.truth, 2)).mean())
    row = {
        "configuration": units[0].label,
        "model": units[0].model,
        "units": len(units),
        "pairs": len(items.truth),
        "single_tap": single,
        **{f"fusion_{name}": value for name, value in accuracy.items()},
        "best_fusion": best,
        **{f"rejection_{key}": value for key, value in disagreement_metrics(items, best).items()},
    }
    confidence, correct = confidence_curve(items, best)
    for coverage, (rate, real) in coverage_table(confidence, correct).items():
        row[f"coverage_{round(100 * coverage)}_accuracy"] = rate
        row[f"coverage_{round(100 * coverage)}_real"] = real
    return Analysis(row, curve_points(confidence, correct))


def analyse(units: list[UnitScores]) -> tuple[pd.DataFrame, dict[str, Analysis]]:
    by_configuration = defaultdict(list)
    for unit in units:
        by_configuration[unit.label].append(unit)
    analyses = {}
    for configuration, members in by_configuration.items():
        analysis = analyse_configuration(members)
        if analysis is not None:
            analyses[configuration] = analysis
    table = pd.DataFrame([analysis.row for analysis in analyses.values()])
    return table, analyses


# --------------------------------------------------------------------------- report


def percent(value: float) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{100 * value:.1f}"


def markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---", "---"] + ["---:"] * (len(header) - 2)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines + [""]


def model_order(models) -> list[str]:
    return sorted(set(models), key=lambda name: S.MODELS.index(name) if name in S.MODELS else len(S.MODELS))


def summary_rows(table: pd.DataFrame, columns: dict[str, str]) -> list[tuple[str, str, pd.Series]]:
    """For each model: its best configuration (highest `single_tap`) and the mean over its configurations."""
    rows = []
    for model in model_order(table["model"]):
        of_model = table[table["model"] == model]
        best = of_model.loc[of_model["single_tap"].idxmax()]
        rows.append((model, f"best: {best['configuration']}", best))
        mean = of_model[list(columns)].mean(numeric_only=True)
        mean["pairs"] = of_model["pairs"].sum()
        rows.append((model, f"mean of {len(of_model)}", mean))
    return rows


def render(table: pd.DataFrame, without: int, unreadable: int, folders: list[Path]) -> str:
    out = [
        "# Double-tap analysis",
        "",
        (
            f"Result folders: {', '.join(str(folder) for folder in folders)}. {len(table)} configurations with pairs, "
            f"{without} result files without scores ignored, {unreadable} unreadable files ignored."
        ),
        "",
        (
            "All values are percentages of items. An item is one pair in one unit (one seed and one outer fold). "
            "The row `best` is the configuration with the highest single-tap accuracy on the pairs. It is chosen on "
            "the test items, so it is optimistic. The row `mean of N` is the unweighted mean over the configurations "
            "of the model (its pairs are the sum). It is the unbiased comparison between models. "
            "See the header of `scripts/double_tap_analysis.py` for the definitions."
        ),
        "",
        "## Fusion of the two taps",
        "",
        (
            "The temperature of a unit is fitted on the test taps of the other outer folds of the same seed. It never "
            "uses a label of the own fold. A unit without another fold has no temperature: the `temperature` "
            "column counts the other units only. The `mean` column equals the double-tap accuracy of the sweep, "
            "except for the linear SVM. It gives margins, not probabilities: the sweep averages the margins, and "
            "the first three fusions here average or combine `softmax(margins)`."
        ),
        "",
    ]
    fusion_columns = {"single_tap": "single tap", **{f"fusion_{name}": name for name in FUSIONS}}
    rows = [
        [model, label, f"{int(values['pairs'])}", *(percent(values[column]) for column in fusion_columns)]
        for model, label, values in summary_rows(table, fusion_columns)
    ]
    out += markdown_table(["model", "configuration", "pairs", *fusion_columns.values()], rows)
    best_names = table.groupby("best_fusion").size().to_dict()
    out += [
        "Number of configurations for each best fusion: "
        + ", ".join(f"{name} {count}" for name, count in sorted(best_names.items()))
        + ".",
        "",
        "## Rejection when the two taps disagree",
        "",
        (
            "A pair whose taps rank different classes first asks for a third tap. The third tap is another test tap "
            "of the same tap point and session, averaged over all candidates. `two taps` uses the best fusion of the "
            "configuration (chosen on the test items, so a little optimistic). `third, majority` and `third, best "
            "fusion` give the accuracy of all pairs when the disagreeing ones use the third tap. "
            "Taps per input is 2 plus the share of pairs that ask for a third tap and have a candidate."
        ),
        "",
    ]
    reject_columns = {
        "rejection_disagree_share": "disagree",
        "rejection_accuracy_agree": "accuracy, agree",
        "rejection_accuracy_disagree": "accuracy, disagree (two taps)",
        "rejection_accuracy_two_taps": "all, two taps",
        "rejection_accuracy_third_majority": "all, third: majority",
        "rejection_accuracy_third_best_fusion": "all, third: best fusion",
    }
    rows = [
        [
            model,
            label,
            *(percent(values[column]) for column in reject_columns),
            f"{values['rejection_expected_taps']:.3f}",
        ]
        for model, label, values in summary_rows(table, {**reject_columns, "rejection_expected_taps": ""})
    ]
    out += markdown_table(["model", "configuration", *reject_columns.values(), "taps per input"], rows)
    without_candidate = int(table["rejection_no_third_tap"].sum())
    out += [
        f"Disagreeing items without a candidate for a third tap (all configurations): {without_candidate}. They stay at two taps.",
        "",
    ]
    out += [
        "## Rejection on low confidence",
        "",
        (
            "Accuracy of the accepted pairs (real coverage in brackets) when the threshold on the top fused score "
            "of the best fusion accepts at least 100, 95, 90 and 80 % of the pairs."
        ),
        "",
    ]
    coverage_columns = {f"coverage_{round(100 * c)}_accuracy": f"{round(100 * c)} %" for c in COVERAGES}
    rows = []
    for model, label, values in summary_rows(
        table, {**coverage_columns, **{f"coverage_{round(100 * c)}_real": "" for c in COVERAGES}}
    ):
        cells = [
            f"{percent(values[f'coverage_{round(100 * c)}_accuracy'])} ({percent(values[f'coverage_{round(100 * c)}_real'])})"
            for c in COVERAGES
        ]
        rows.append([model, label, *cells])
    out += markdown_table(["model", "configuration", *coverage_columns.values()], rows)
    out += ["![accuracy against coverage](accuracy_coverage.png)", ""]
    return "\n".join(out)


def draw_figure(table: pd.DataFrame, analyses: dict[str, Analysis], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, grid, surface = "#191919", "#e7e7e7", "#ffffff"
    best = []
    for model in model_order(table["model"]):
        of_model = table[table["model"] == model]
        best.append((model, of_model.loc[of_model["single_tap"].idxmax()]))
    best = sorted(best, key=lambda entry: -entry[1]["single_tap"])[:MAXIMUM_SERIES]
    # The colour follows the model, in the fixed order of `touchwood.sweep.MODELS`.
    slot = {model: index for index, model in enumerate(model_order(table["model"]))}
    figure, axis = plt.subplots(figsize=(7.5, 4.5), facecolor=surface)
    axis.set_facecolor(surface)
    for model, row in best:
        coverage, accuracy = analyses[row["configuration"]].coverage_curve
        index = slot[model] % len(SERIES_COLOURS)
        axis.plot(
            100 * coverage,
            100 * accuracy,
            color=SERIES_COLOURS[index],
            marker=SERIES_MARKERS[index],
            markevery=max(len(coverage) // 8, 1),
            markersize=5,
            linewidth=2,
            label=f"{model} ({row['configuration']}, {row['best_fusion']})",
        )
    axis.set_xlabel("coverage: pairs accepted (%)", color=ink)
    axis.set_ylabel("accuracy of the accepted pairs (%)", color=ink)
    axis.set_title("Double tap: accuracy against coverage, best configuration of each model", color=ink, fontsize=10)
    axis.set_xlim(101, 40)  # the curve below 40 % coverage rests on few pairs
    axis.grid(color=grid, linewidth=0.8)
    axis.tick_params(colors="#666666")
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#c2c2c2")
    axis.legend(fontsize=7, frameon=False, labelcolor=ink)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor=surface)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="result folders written with --save-scores")
    parser.add_argument("--output", type=Path, help="folder of the report (default: double_tap in the first folder)")
    arguments = parser.parse_args(argv)
    try:
        units, without, unreadable = read_scores(arguments.folders)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    if not units:
        print(
            f"no result file with scores in {', '.join(map(str, arguments.folders))}. Run sweep.py with --save-scores.",
            file=sys.stderr,
        )
        return 2
    table, analyses = analyse(units)
    if table.empty:
        print("the result files hold no complete pair of taps (see tap_pair in host/DATASET.md)", file=sys.stderr)
        return 2
    output = arguments.output or arguments.folders[0] / "double_tap"
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.md").write_text(render(table, without, unreadable, arguments.folders))
    table.to_csv(output / "configurations.csv", index=False)
    draw_figure(table, analyses, output / "accuracy_coverage.png")
    print(f"{len(table)} configurations, report in {output / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
