"""Merge the result files of `sweep.py` into tables.

    uv run python scripts/summarise_sweep.py results/sweep
    uv run python scripts/summarise_sweep.py results/node0 results/node1 --output results/summary

Files written to `--output` (default: the first result folder):
- `units.csv`: one row per unit (configuration, seed, outer fold);
- `configurations.csv`: one row per configuration, with the mean and the spread of the
  accuracy and of the balanced accuracy over its units, sorted by mean accuracy;
- `summary.md`: the best configurations and the comparison tables.

The spread is the standard deviation over the units of a configuration (outer folds and seeds).
The folds of one seed share their training taps, so the units are not independent: the spread
describes the variation, it is not a confidence interval.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = ("accuracy", "balanced_accuracy")
KEYS = ["zones", "model", "boards", "sensors", "time_differences"]
TOP = 15
SENSOR_ORDER = ["microphone", "imu", "both"]


def read_units(folders: list[Path]) -> pd.DataFrame:
    """One row per result file. A unit that appears in several folders counts once (the last one wins)."""
    rows = {}
    for folder in folders:
        for path in sorted(Path(folder).glob("*/*.json")):
            result = json.loads(path.read_text())
            configuration = result["configuration"]
            rows[result["unit"]] = {
                "unit": result["unit"],
                "zones": configuration["zones"],
                "model": configuration["model"],
                "boards": "".join(configuration["boards"]),
                "n_boards": len(configuration["boards"]),
                "sensors": configuration["sensors"],
                "time_differences": bool(configuration["time_differences"]),
                "seed": result["seed"],
                "fold": result["fold"],
                "outer_folds": result["outer_folds"],
                "accuracy": result["accuracy"],
                "balanced_accuracy": result["balanced_accuracy"],
                "n_test": result["n_test"],
                "unseen_test_taps": result.get("unseen_test_taps", 0),
                "grouping": result.get("grouping", "point"),
                "chosen_parameters": json.dumps(result["chosen_parameters"], sort_keys=True),
                "seconds": result["seconds"],
                "quick": result.get("quick", False),
            }
    if not rows:
        raise SystemExit("no result file found")
    return pd.DataFrame(list(rows.values()))


def per_configuration(units: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread of the metrics over the units of each configuration, sorted by mean accuracy."""
    keys = KEYS + ["n_boards"]
    grouped = units.groupby(keys, sort=False)
    table = grouped.agg(
        units=("accuracy", "size"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        seconds_mean=("seconds", "mean"),
        outer_folds=("outer_folds", "first"),
    ).reset_index()
    seeds = units.groupby("zones")["seed"].nunique().rename("seeds")
    table = table.join(seeds, on="zones")
    table["complete"] = table["units"] == table["outer_folds"] * table["seeds"]
    table["accuracy_std"] = table["accuracy_std"].fillna(0.0)
    table["balanced_accuracy_std"] = table["balanced_accuracy_std"].fillna(0.0)
    return table.sort_values(["zones", "accuracy_mean"], ascending=[True, False]).reset_index(drop=True)


def factor_table(configurations: pd.DataFrame, factor: str) -> pd.DataFrame:
    """For each zone grid, model and level of `factor`: the best and the mean configuration accuracy.

    The best is the highest mean accuracy over the configurations of that level, so it answers
    "what can this level reach". The mean is over all configurations of that level (every
    combination of the other factors), so it answers "what does this level do on average".
    """
    grouped = configurations.groupby(["zones", "model", factor])["accuracy_mean"]
    table = grouped.agg(best="max", mean="mean", configurations="size").reset_index()
    wide = table.pivot(index=["zones", "model"], columns=factor, values=["best", "mean"]).round(3)
    if factor == "time_differences":
        wide = wide.rename(columns={False: "without", True: "with"})
    if factor == "sensors":
        wide = wide.reindex(columns=[s for s in SENSOR_ORDER if s in set(table[factor])], level=1)
    return wide


def time_pairs(configurations: pd.DataFrame) -> pd.DataFrame:
    """Paired comparison: the same configuration with and without time differences (two boards or more)."""
    keys = [k for k in KEYS if k != "time_differences"]
    multi = configurations[configurations["n_boards"] >= 2]
    on = multi[multi["time_differences"]].set_index(keys)["accuracy_mean"]
    off = multi[~multi["time_differences"]].set_index(keys)["accuracy_mean"]
    pairs = pd.concat({"with": on, "without": off}, axis=1).dropna()
    pairs["difference"] = pairs["with"] - pairs["without"]
    grouped = pairs.groupby(["zones", "model"])["difference"]
    return grouped.agg(pairs="size", mean_difference="mean", wins=lambda d: int((d > 0).sum())).round(3)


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


def render(units: pd.DataFrame, configurations: pd.DataFrame) -> str:
    lines = ["# Sweep summary", ""]
    lines += [
        (
            f"- units: {len(units)}, configurations: {len(configurations)}, "
            f"zone grids: {', '.join(sorted(units['zones'].unique()))}"
        ),
        f"- incomplete configurations (fewer units than outer folds x seeds): {int((~configurations['complete']).sum())}",
        "- accuracy is the share of correct zones on the outer test folds; chance level is 1 over the number of zones",
    ]
    if units["quick"].any():
        lines.append("- some units come from `--quick`: they check the pipeline and are not a result")
    unseen = units["unseen_test_taps"].sum()
    if unseen:
        lines.append(f"- {int(unseen)} test taps belong to a zone that no training tap had (counted as errors)")
    for zones, group in configurations.groupby("zones", sort=False):
        lines += ["", f"## Zone grid {zones}: best {TOP} configurations", ""]
        columns = ["model", "boards", "sensors", "time_differences", "units", "accuracy_mean", "accuracy_std"]
        columns += ["balanced_accuracy_mean", "complete"]
        top = group.head(TOP)[columns].round(3)
        lines.append(markdown_table(top))
    comparisons = [
        ("Number of boards (1, 2 or 3)", "n_boards"),
        ("Sensors (microphone, IMU or both)", "sensors"),
        ("Time differences between the boards (two boards or more)", "time_differences"),
    ]
    for title, factor in comparisons:
        subject = configurations[configurations["n_boards"] >= 2] if factor == "time_differences" else configurations
        lines += [
            "",
            f"## {title}",
            "",
            "Mean accuracy of the best configuration and of all configurations of each level.",
            "",
        ]
        lines.append(markdown_table(factor_table(subject, factor)))
    lines += [
        "",
        "## Time differences, paired",
        "",
        "Same board subset, sensors, model and zone grid, with and without time differences.",
        "",
    ]
    lines.append(markdown_table(time_pairs(configurations)))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="result folders of sweep.py")
    parser.add_argument("--output", type=Path, help="folder for the tables (default: the first result folder)")
    arguments = parser.parse_args(argv)
    output = arguments.output or arguments.folders[0]
    output.mkdir(parents=True, exist_ok=True)
    units = read_units(arguments.folders)
    configurations = per_configuration(units)
    units.sort_values("unit").to_csv(output / "units.csv", index=False)
    configurations.to_csv(output / "configurations.csv", index=False)
    (output / "summary.md").write_text(render(units, configurations))
    print(f"{len(units)} units, {len(configurations)} configurations -> {output}")


if __name__ == "__main__":
    main()
