"""Merge the result files of `sweep.py` into tables.

    uv run python scripts/summarise_sweep.py results/sweep
    uv run python scripts/summarise_sweep.py results/node0 results/node1 --output results/summary

Files written to `--output` (default: the first result folder):
- `units.csv`: one row per unit (configuration, seed, outer fold, held-out session or held-out condition);
- `configurations.csv`: one row per configuration, with the mean and the spread of the
  accuracy and of the balanced accuracy over its units, sorted by mean accuracy;
- `learning_curve.csv`: the learning-curve table of `summary.md`, written only when a result has a
  training fraction below 1. `scripts/plot_learning_curve.py` draws it;
- `summary.md`: the best configurations, the comparison tables and the learning curve. They use only
  the complete configurations (all outer folds and seeds done). The incomplete ones stay in
  `configurations.csv` with `complete` false. The rankings and the comparisons use the training
  fraction 1 only. The learning curve compares the fractions. If the results use a per-tap time-difference
  normalisation, the tables keep each normalisation on its own rows and compare it with the raw differences.
  The held-out tables compare session and condition results with outer-fold results for matching configurations.
  The double-tap table compares single-tap and double-tap scores on the same taps.

A result file that is partial or corrupt is ignored and counted in the output.

The spread is the standard deviation over the units of a configuration (outer folds and seeds).
The folds of one seed share their training taps, so the units are not independent: the spread
describes the variation, it is not a confidence interval.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from touchwood.sweep import recorded_cnn_backend, recorded_cnn_grid, tap_selection_options

METRICS = ("accuracy", "balanced_accuracy")
NORMALISATION = "time_difference_normalisation"
KEYS = ["zones", "model", "boards", "sensors", "time_differences", NORMALISATION, "train_fraction"]
SESSION_KEYS = ["train_sessions", "test_session"]
EVALUATION_KEYS = [*SESSION_KEYS, "test_condition"]
TOP = 15
SENSOR_ORDER = ["microphone", "imu", "both"]


# A caveat for the zone grids where the twin tap of a test tap is in the training set.
SEEN_SQUARE_CAVEAT = (
    "> Caveat for the zone grid 16x8: each zone is one square. The folds group by tap, so a square can appear in "
    "both the training and test sets. The result measures the recognition of an already seen square. "
    "Do not compare it with the grids 4x2 and 8x4."
)


def read_units(folders: list[Path]) -> pd.DataFrame:
    """One row per valid result file. A unit that appears in several folders counts once (the last one wins).

    A file that is partial or corrupt is ignored: the number of such files is in the `ignored` attribute of the result (`frame.attrs`).
    """
    rows = {}
    ignored = 0
    expected_selection = None
    first_path = None
    expected_cnn_grid = None
    expected_cnn_backend = None
    first_cnn_path = None
    for folder in folders:
        for path in sorted(Path(folder).glob("*/*.json")):
            try:
                result = json.loads(path.read_text())
                configuration = result["configuration"]
                row = {
                    "unit": result["unit"],
                    "zones": configuration["zones"],
                    "model": configuration["model"],
                    "cnn_backend": recorded_cnn_backend(result),
                    "boards": "".join(configuration["boards"]),
                    "n_boards": len(configuration["boards"]),
                    "sensors": configuration["sensors"],
                    "time_differences": bool(configuration["time_differences"]),
                    NORMALISATION: configuration.get(NORMALISATION, "none"),
                    "seed": result["seed"],
                    "fold": result["fold"],
                    "outer_folds": result["outer_folds"],
                    "train_sessions": json.dumps(result.get("train_sessions", []), ensure_ascii=False),
                    "test_session": result.get("test_session", ""),
                    "test_sessions": json.dumps(result.get("test_sessions", []), ensure_ascii=False),
                    "test_condition": result.get("test_condition", ""),
                    "train_conditions": json.dumps(result.get("train_conditions", []), ensure_ascii=False),
                    "test_conditions": json.dumps(result.get("test_conditions", []), ensure_ascii=False),
                    "requested_seeds": result.get("requested_seeds", 0),
                    "accuracy": result["accuracy"],
                    "balanced_accuracy": result["balanced_accuracy"],
                    "double_tap_accuracy": result.get("double_tap_accuracy"),
                    "single_tap_accuracy_on_pairs": result.get("single_tap_accuracy_on_pairs"),
                    "n_double_tap_pairs": result.get("n_double_tap_pairs", 0),
                    "double_tap_skip_reason": result.get("double_tap_skip_reason"),
                    "n_test": result["n_test"],
                    "n_train": result.get("n_train"),
                    "train_fraction": result.get("train_fraction", 1.0),
                    "unseen_test_taps": result.get("unseen_test_taps", 0),
                    "grouping": result.get("grouping", "point"),
                    "inner_grouping": result.get("inner_grouping", "point"),
                    "chosen_parameters": json.dumps(result["chosen_parameters"], sort_keys=True),
                    "seconds": result["seconds"],
                    "quick": result.get("quick", False),
                }
                selection = tap_selection_options(result.get("dataset", {}))
                cnn_grid = recorded_cnn_grid(result)
            except (OSError, ValueError, KeyError, TypeError):
                ignored += 1
                continue
            if expected_selection is None:
                first_path, expected_selection = path, selection
            elif selection != expected_selection:
                raise SystemExit(
                    f"tap selection mismatch between {first_path} and {path}. "
                    f"Found {expected_selection} and {selection}. "
                    "Merge only results with the same condition and confidence options."
                )
            if cnn_grid is not None:
                if expected_cnn_grid is None:
                    first_cnn_path, expected_cnn_grid = path, cnn_grid
                    expected_cnn_backend = row["cnn_backend"]
                elif cnn_grid != expected_cnn_grid:
                    raise SystemExit(
                        f"CNN grid mismatch between {first_cnn_path} and {path}. "
                        f"Found {expected_cnn_grid} and {cnn_grid}. "
                        "Merge only CNN results with the same grid."
                    )
                if row["cnn_backend"] != expected_cnn_backend:
                    raise SystemExit(
                        f"CNN backend mismatch between {first_cnn_path} and {path}. "
                        f"Found {expected_cnn_backend} and {row['cnn_backend']}. "
                        "Merge only CNN results with the same backend."
                    )
            rows[result["unit"]] = row
    if not rows:
        raise SystemExit(f"no valid result file found ({ignored} ignored)")
    frame = pd.DataFrame(list(rows.values()))
    frame.attrs["ignored"] = ignored
    return frame


def within_folds(table: pd.DataFrame) -> pd.Series:
    return (table["test_session"] == "") & (table["test_condition"] == "")


def per_configuration(units: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread of the metrics over the units of each configuration, sorted by mean accuracy."""
    # Within-session folds can contain different sessions in their training parts.
    scored_pairs = units["n_double_tap_pairs"].where(units["double_tap_accuracy"].notna(), 0)
    units = units.assign(
        train_sessions=units["train_sessions"].where(units["test_session"] != "", "[]"),
        scored_pairs=scored_pairs,
        correct_pairs=units["double_tap_accuracy"].astype(float) * scored_pairs,
        correct_single=units["single_tap_accuracy_on_pairs"].astype(float) * 2 * scored_pairs,
    )
    keys = KEYS + EVALUATION_KEYS + ["n_boards"]
    grouped = units.groupby(keys, sort=False)
    table = grouped.agg(
        units=("accuracy", "size"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        n_double_tap_pairs=("n_double_tap_pairs", "sum"),
        scored_pairs=("scored_pairs", "sum"),
        correct_pairs=("correct_pairs", "sum"),
        correct_single=("correct_single", "sum"),
        seconds_mean=("seconds", "mean"),
        outer_folds=("outer_folds", "first"),
        requested_seeds=("requested_seeds", "max"),
    ).reset_index()
    table["double_tap_accuracy"] = table.pop("correct_pairs") / table["scored_pairs"]
    table["single_tap_accuracy_on_pairs"] = table.pop("correct_single") / (2 * table["scored_pairs"])
    seed_keys = ["zones", *EVALUATION_KEYS]
    seeds = units.groupby(seed_keys)["seed"].nunique().rename("seeds")
    table = table.join(seeds, on=seed_keys)
    table["seeds"] = table[["seeds", "requested_seeds"]].max(axis=1)
    table = table.drop(columns="requested_seeds")
    table["complete"] = table["units"] == table["outer_folds"].clip(lower=1) * table["seeds"]
    # The spread of a configuration with one unit is undefined (NaN), not zero.
    return table.sort_values(["zones", "accuracy_mean"], ascending=[True, False]).reset_index(drop=True)


def comparison_keys(table: pd.DataFrame, *keys: str) -> list[str]:
    """`keys`, plus the time-difference normalisation if a row uses one, so that a table does not mix them."""
    return [*keys, NORMALISATION] if (table[NORMALISATION] != "none").any() else list(keys)


def factor_table(configurations: pd.DataFrame, factor: str) -> pd.DataFrame:
    """For each zone grid, model and level of `factor`: the best and the mean configuration accuracy.

    The best is the highest mean accuracy over the configurations of that level, so it answers
    "what can this level reach". The mean is over all configurations of that level (every
    combination of the other factors), so it answers "what does this level do on average".
    """
    keys = comparison_keys(configurations, "zones", "model")
    if NORMALISATION in keys:  # A configuration without time differences has no normalisation, not "none".
        labels = configurations[NORMALISATION].where(configurations["time_differences"], "-")
        configurations = configurations.assign(**{NORMALISATION: labels})
    grouped = configurations.groupby([*keys, factor])["accuracy_mean"]
    table = grouped.agg(best="max", mean="mean", configurations="size").reset_index()
    wide = table.pivot(index=keys, columns=factor, values=["best", "mean"]).round(3)
    if factor == "time_differences":
        wide = wide.rename(columns={False: "without", True: "with"})
    if factor == "sensors":
        wide = wide.reindex(columns=[s for s in SENSOR_ORDER if s in set(table[factor])], level=1)
    return wide


def time_pairs(configurations: pd.DataFrame) -> pd.DataFrame:
    """Paired comparison: the same configuration with and without time differences (two boards or more)."""
    keys = [k for k in KEYS if k not in ("time_differences", NORMALISATION)]
    multi = configurations[configurations["n_boards"] >= 2]
    on = multi[multi["time_differences"]][[*keys, NORMALISATION, "accuracy_mean"]]
    off = multi[~multi["time_differences"]][[*keys, "accuracy_mean"]]
    pairs = on.merge(off, on=keys, suffixes=("_with", "_without"))
    pairs = pairs.rename(columns={"accuracy_mean_with": "with", "accuracy_mean_without": "without"})
    if pairs.empty:
        return pairs
    pairs["difference"] = pairs["with"] - pairs["without"]
    grouped = pairs.groupby(comparison_keys(pairs, "zones", "model"))["difference"]
    return grouped.agg(pairs="size", mean_difference="mean", wins=lambda d: int((d > 0).sum())).round(3)


def augmentation_pairs(
    configurations: pd.DataFrame, base_model: str = "cnn", augmented_model: str = "cnn_aug"
) -> pd.DataFrame:
    """Paired comparison of the CNN with and without training augmentation."""
    keys = [k for k in KEYS if k != "model"]
    base = configurations[configurations["model"] == base_model].set_index(keys)["accuracy_mean"]
    augmented = configurations[configurations["model"] == augmented_model].set_index(keys)["accuracy_mean"]
    pairs = pd.concat({augmented_model: augmented, base_model: base}, axis=1).dropna()
    if pairs.empty:
        return pairs
    pairs["difference"] = pairs[augmented_model] - pairs[base_model]
    pairs = pairs.reset_index()
    grouped = pairs.groupby(comparison_keys(pairs, "zones"))["difference"]
    return grouped.agg(pairs="size", mean_difference="mean", wins=lambda d: int((d > 0).sum())).round(3)


def normalisation_pairs(configurations: pd.DataFrame) -> pd.DataFrame:
    """Paired comparison of each time-difference normalisation with the raw time differences."""
    keys = [k for k in KEYS if k != NORMALISATION]
    timed = configurations[configurations["time_differences"]]
    raw = timed[timed[NORMALISATION] == "none"][[*keys, "accuracy_mean"]]
    other = timed[timed[NORMALISATION] != "none"][[*keys, NORMALISATION, "accuracy_mean"]]
    pairs = other.merge(raw, on=keys, suffixes=("", "_none"))
    if pairs.empty:
        return pairs
    pairs["difference"] = pairs["accuracy_mean"] - pairs["accuracy_mean_none"]
    grouped = pairs.groupby(["zones", "model", NORMALISATION])["difference"]
    return grouped.agg(pairs="size", mean_difference="mean", wins=lambda d: int((d > 0).sum())).reset_index().round(3)


def learning_curve(units: pd.DataFrame, configurations: pd.DataFrame) -> pd.DataFrame:
    """For each zone grid, model and training fraction: the best and the mean configuration accuracy.

    A zone grid and model has rows if it has a complete result with a fraction below 1. Its rows
    compare the same configurations: those that are complete at every fraction of this zone grid and
    model. `n_train_mean` is the mean number of training taps of their units. The zone grid 16x8 has
    no training fraction below 1, so it is left out.
    """
    units = units[within_folds(units)]
    complete = configurations[
        configurations["complete"] & (configurations["zones"] != "16x8") & within_folds(configurations)
    ]
    training = units.groupby(KEYS, sort=False)["n_train"].mean().rename("n_train_mean")
    by_tap = (
        (units["inner_grouping"] == "tap").groupby([units[k] for k in KEYS], sort=False).any().rename("inner_by_tap")
    )
    complete = complete.join(training, on=KEYS).join(by_tap, on=KEYS)
    configuration = ["boards", "sensors", "time_differences"]
    groups = comparison_keys(complete, "zones", "model")
    tables = []
    for _, group in complete.groupby(groups):
        fractions = group["train_fraction"].nunique()
        if not (group["train_fraction"] < 1.0).any():
            continue
        common = group[group.groupby(configuration)["train_fraction"].transform("nunique") == fractions]
        tables.append(
            common.groupby([*groups, "train_fraction"])
            .agg(
                configurations=("accuracy_mean", "size"),
                n_train_mean=("n_train_mean", "mean"),
                best=("accuracy_mean", "max"),
                mean=("accuracy_mean", "mean"),
                inner_by_tap=("inner_by_tap", "any"),
            )
            .reset_index()
        )
    tables = [t for t in tables if not t.empty]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def held_out_table(configurations: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Best and mean held-out accuracy and outer-fold accuracy for matching configurations."""
    test_field = f"test_{kind}"
    complete = configurations[configurations["complete"] & (configurations["train_fraction"] == 1.0)]
    cross = complete[complete[test_field] != ""]
    baseline = complete[within_folds(complete)][KEYS + ["accuracy_mean"]]
    paired = cross.merge(baseline, on=KEYS, suffixes=("", "_within"))
    groups = (SESSION_KEYS if kind == "session" else [test_field]) + comparison_keys(cross, "zones", "model")
    all_results = cross.groupby(groups).agg(
        configurations=("accuracy_mean", "size"),
        cross_best=("accuracy_mean", "max"),
        cross_mean=("accuracy_mean", "mean"),
    )
    matched_results = paired.groupby(groups).agg(
        matched=("accuracy_mean", "size"),
        matched_cross_best=("accuracy_mean", "max"),
        matched_cross_mean=("accuracy_mean", "mean"),
        within_best=("accuracy_mean_within", "max"),
        within_mean=("accuracy_mean_within", "mean"),
    )
    table = all_results.join(matched_results).reset_index()
    table["matched"] = table["matched"].fillna(0).astype(int)
    if kind == "session":
        table["train_sessions"] = table["train_sessions"].map(lambda names: ", ".join(json.loads(names)))
    return table


def markdown_table(table: pd.DataFrame) -> str:
    """A pipe table. Index levels and multi-level columns become plain columns."""
    unnamed = not isinstance(table.index, pd.MultiIndex) and table.index.name is None
    flat = table.reset_index(drop=unnamed)
    flat.columns = [
        " ".join(str(part) for part in column if part != "") if isinstance(column, tuple) else str(column)
        for column in flat.columns
    ]

    def cell(value) -> str:
        if isinstance(value, float):
            return "-" if pd.isna(value) else f"{value:.3f}"
        return str(value)

    rows = [[cell(v) for v in row] for row in flat.itertuples(index=False)]
    lines = ["| " + " | ".join(flat.columns) + " |", "|" + "---|" * len(flat.columns)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def table_block(table: pd.DataFrame) -> list[str]:
    """The pipe table of `table`, then the caveat of the grid 16x8 if one row belongs to that grid."""
    if table.empty:
        return ["No complete configuration."]
    zones = table["zones"] if "zones" in table.columns else table.index.get_level_values("zones")
    lines = [markdown_table(table)]
    if "16x8" in set(zones):
        lines += ["", SEEN_SQUARE_CAVEAT]
    return lines


def held_out_block(units: pd.DataFrame, configurations: pd.DataFrame, kind: str) -> list[str]:
    """Show held-out results when the inputs include this evaluation."""
    test_field = f"test_{kind}"
    held_out = units[test_field] != ""
    if not held_out.any():
        return []
    table = held_out_table(configurations, kind)
    title = "Cross-session evaluation" if kind == "session" else "Held-out condition evaluation"
    lines = ["", f"## {title}", ""]
    if units.loc[held_out, "quick"].any():
        lines += ["Some units in this table use `--quick` to check the pipeline.", ""]
    if table.empty:
        return lines + ["No complete configuration."]
    lines += [
        f"Each run tests on all eligible taps of the held-out {kind}. The cross columns use all complete configurations.",
        f"The matched columns compare held-out {kind} accuracy and outer-fold accuracy over the same configurations.",
        f"The outer folds pool eligible taps from all selected {kind}s. The held-out fits exclude the test {kind}.",
        "",
        markdown_table(table),
    ]
    if ((table["zones"] == "16x8") & (table["matched"] > 0)).any():
        lines += ["", "The outer-fold baseline for 16x8 uses the twin-tap split described above."]
    return lines


def normalisation_block(configurations: pd.DataFrame, title: str) -> list[str]:
    """The paired comparison of the time-difference normalisations, if the results have one."""
    table = normalisation_pairs(configurations)
    if table.empty:
        return []
    lines = [
        "",
        f"## {title}",
        "",
        "Same configuration, with a per-tap normalisation and with the raw differences.",
        "",
    ]
    return lines + table_block(table)


def double_tap_block(configurations: pd.DataFrame) -> list[str]:
    """Compare single and paired scores over the same taps of each complete configuration."""
    scored = configurations[configurations["complete"] & (configurations["scored_pairs"] > 0)]
    if scored.empty:
        return []
    table = (
        scored.groupby(comparison_keys(scored, "zones", "model") + ["train_fraction", "test_session", "test_condition"])
        .agg(
            configurations=("scored_pairs", "size"),
            scored_pairs=("scored_pairs", "sum"),
            single_tap_accuracy=("single_tap_accuracy_on_pairs", "mean"),
            double_tap_accuracy=("double_tap_accuracy", "mean"),
        )
        .reset_index()
    )
    lines = [
        "",
        "## Single taps and double taps",
        "",
        "Both scores use the taps in complete test pairs from the same configurations.",
        "Scores count each test pair within its configuration, then give equal weight to each configuration.",
        "",
        markdown_table(table),
    ]
    if ((table["zones"] == "16x8") & within_folds(table)).any():
        lines += ["", SEEN_SQUARE_CAVEAT]
    return lines


def render(units: pd.DataFrame, configurations: pd.DataFrame) -> str:
    """The Markdown summary. The rankings, the comparisons and the learning curve use complete configurations only."""
    extra_sections = (
        held_out_block(units, configurations, "session")
        + held_out_block(units, configurations, "condition")
        + double_tap_block(configurations)
    )
    complete_held_out = configurations[
        configurations["complete"] & ~within_folds(configurations) & (configurations["train_fraction"] == 1.0)
    ]
    for (kind, name), group in complete_held_out.groupby(["test_session", "test_condition"]):
        title = f"Time-difference normalisation, paired, held out {kind or name}"
        extra_sections += normalisation_block(group, title)
    reduced = int((~(configurations["train_fraction"] == 1.0)).sum())
    incomplete = int((~configurations["complete"]).sum())
    lines = ["# Sweep summary", ""]
    lines += [
        (
            f"- units: {len(units)}, configurations: {len(configurations)}, "
            f"zone grids: {', '.join(sorted(units['zones'].unique()))}"
        ),
        (
            f"- incomplete configurations: {incomplete} "
            "(missing folds or seeds). They are left out of the rankings and the comparisons "
            "below. They stay in `configurations.csv`."
        ),
        "- accuracy is the share of correct zones on the test taps. Chance level is 1 over the number of zones",
        "- the spread is the standard deviation over the units; it is empty (`-`) for a configuration with one unit",
    ]
    if reduced:
        lines.append(
            f"- {reduced} configurations have a training fraction below 1. The rankings and the comparisons "
            "by board, sensor, time differences and augmentation use the training fraction 1"
        )
    ignored = units.attrs.get("ignored", 0)
    if ignored:
        lines.append(f"- {ignored} result file(s) were partial or corrupt and are ignored: run the sweep again")
    if units["quick"].any():
        lines.append("- some units come from `--quick`: they check the pipeline and are not a result")
    unseen = units["unseen_test_taps"].sum()
    if unseen:
        lines.append(f"- {int(unseen)} test taps belong to a zone that no training tap had (counted as errors)")
    units = units[within_folds(units)]
    configurations = configurations[within_folds(configurations)]
    if units.empty:
        return "\n".join(lines + extra_sections) + "\n"
    complete = configurations[configurations["complete"] & (configurations["train_fraction"] == 1.0)]
    if "16x8" in set(units["zones"]):
        lines += ["", SEEN_SQUARE_CAVEAT]
    for zones, group in complete.groupby("zones", sort=False):
        lines += ["", f"## Zone grid {zones}: best {TOP} complete configurations", ""]
        columns = comparison_keys(complete, "zones", "model") + ["boards", "sensors", "time_differences", "units"]
        columns += ["accuracy_mean", "accuracy_std"]
        columns += ["balanced_accuracy_mean"]
        lines += table_block(group.head(TOP)[columns].round(3))
    comparisons = [
        ("Number of boards", "n_boards"),
        ("Sensors (microphone, IMU or both)", "sensors"),
        ("Time differences between the boards (two boards or more)", "time_differences"),
    ]
    for title, factor in comparisons:
        subject = complete[complete["n_boards"] >= 2] if factor == "time_differences" else complete
        lines += [
            "",
            f"## {title}",
            "",
            "Mean accuracy of the best configuration and of all configurations of each level.",
            "",
        ]
        lines += ["No complete configuration."] if subject.empty else table_block(factor_table(subject, factor))
    lines += [
        "",
        "## Time differences, paired",
        "",
        "Same board subset, sensors, model and zone grid, with and without time differences.",
        "",
    ]
    lines += table_block(time_pairs(complete))
    lines += normalisation_block(complete, "Time-difference normalisation, paired")
    lines += [
        "",
        "## CNN augmentation, paired",
        "",
        "Same board subset, sensors, time differences and zone grid, with and without augmentation.",
        "",
    ]
    lines += table_block(augmentation_pairs(complete))
    hybrid_pairs = augmentation_pairs(complete, "cnn_hybrid", "cnn_hybrid_aug")
    if not hybrid_pairs.empty:
        lines += ["", "## Hybrid CNN augmentation, paired", ""]
        lines += table_block(hybrid_pairs)
    lines += ["", "## Learning curve", ""]
    curve = learning_curve(units, configurations)
    if curve.empty:
        lines.append("No learning-curve result.")
    else:
        lines += [
            (
                "A training fraction below 1 keeps that share of the tap points of each outer training part. The test "
                "folds do not change. `best` is the highest mean accuracy of one configuration and `mean` is the mean "
                "over the configurations. All fractions of one zone grid and model use the same configurations. "
                "`inner_by_tap` is true where a zone keeps one point: the inner folds then group by tap, so the "
                "hyperparameters are chosen with the twin tap of each inner test tap in the inner training part. "
                "The outer test folds stay grouped by point, so this bias does not change `best` and `mean`."
            ),
            "",
        ]
        if "16x8" in set(units["zones"]):
            lines += [
                (
                    "The zone grid 16x8 is left out: each zone is one point, so no smaller training set keeps "
                    "whole points and every zone."
                ),
                "",
            ]
        lines += table_block(curve)
    return "\n".join(lines + extra_sections) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="result folders of sweep.py")
    parser.add_argument("--output", type=Path, help="folder for the tables (default: the first result folder)")
    arguments = parser.parse_args(argv)
    output = arguments.output or arguments.folders[0]
    units = read_units(arguments.folders)
    output.mkdir(parents=True, exist_ok=True)
    configurations = per_configuration(units)
    units.sort_values("unit").to_csv(output / "units.csv", index=False)
    configurations.to_csv(output / "configurations.csv", index=False)
    curve = learning_curve(units, configurations)
    if not curve.empty:
        curve.to_csv(output / "learning_curve.csv", index=False)
    else:
        (output / "learning_curve.csv").unlink(missing_ok=True)  # no stale curve from an earlier merge
    (output / "summary.md").write_text(render(units, configurations))
    ignored = units.attrs.get("ignored", 0)
    print(f"{len(units)} units, {len(configurations)} configurations -> {output}")
    if ignored:
        print(f"{ignored} partial or corrupt result file(s) ignored")


if __name__ == "__main__":
    main()
