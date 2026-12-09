"""Draw the learning curve of a sweep: accuracy against the number of training taps.

    uv run python scripts/plot_learning_curve.py results/summary/learning_curve.csv
    uv run python scripts/plot_learning_curve.py results/summary/learning_curve.csv --output figure.svg --statistic mean

The input is the `learning_curve.csv` that `scripts/summarise_sweep.py` writes. The figure has one
panel for each zone grid. Each line is one model. The y value is the accuracy of the best
configuration (`--statistic best`, default) or the mean over the configurations (`--statistic mean`),
and the x value is the mean number of training taps of the units. A dotted line shows the chance
level (1 over the number of zones). The output format follows the file extension (PNG, SVG or PDF).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Order of the legend and the colours: the handcrafted-feature models first, then the CNN models.
MODEL_ORDER = (
    "rf",
    "logreg",
    "linsvm",
    "knn",
    "riemann",
    "cnn_hybrid",
    "cnn_aug",
    "cnn",
    "cnn_hybrid_aug",
    "cnn_points",
    "cnn_hybrid_points",
)
MODEL_NAMES = {
    "rf": "Random forest",
    "logreg": "Logistic regression",
    "linsvm": "Linear support vector machine",
    "knn": "k nearest neighbours",
    "riemann": "Riemannian (covariance)",
    "cnn_hybrid": "CNN hybrid",
    "cnn_aug": "CNN + augmentation",
    "cnn": "CNN",
    "cnn_hybrid_aug": "CNN hybrid + augmentation",
    "cnn_points": "CNN trained on points",
    "cnn_hybrid_points": "CNN hybrid trained on points",
}
# Models drawn with a dashed line: the CNN models without the handcrafted features.
DASHED = {"cnn", "cnn_aug", "cnn_points"}


def zone_count(zones: str) -> int:
    columns, rows = zones.split("x")
    return int(columns) * int(rows)


def plot(curve: pd.DataFrame, statistic: str, title: str | None):
    grids = sorted(curve["zones"].unique(), key=zone_count)
    models = [m for m in MODEL_ORDER if m in set(curve["model"])]
    models += sorted(set(curve["model"]) - set(models))
    if len(models) <= 10:
        palette = [f"C{index}" for index in range(len(models))]
    else:
        colour_map = plt.get_cmap("tab20" if len(models) <= 20 else "hsv", len(models))
        palette = [colour_map(index) for index in range(len(models))]
    colours = dict(zip(models, palette))
    figure, axes = plt.subplots(1, len(grids), figsize=(5.5 * len(grids), 4.2), sharey=True, squeeze=False)
    for axis, zones in zip(axes[0], grids):
        grid = curve[curve["zones"] == zones]
        for model in models:
            rows = grid[grid["model"] == model].sort_values("n_train_mean")
            if rows.empty:
                continue
            axis.plot(
                rows["n_train_mean"],
                100 * rows[statistic],
                marker="o",
                linestyle="--" if model in DASHED else "-",
                color=colours[model],
                label=MODEL_NAMES.get(model, model),
            )
        axis.axhline(100 / zone_count(zones), color="grey", linestyle=":", linewidth=1, label="Chance level")
        axis.set_title(f"{zones} zones")
        axis.set_xlabel("Training taps")
        axis.set_ylim(0, 100)
        axis.grid(True, alpha=0.3)
    axes[0][0].set_ylabel(f"Accuracy, {'best configuration' if statistic == 'best' else 'mean of configurations'} (%)")
    handles = {}
    for axis in axes[0]:
        for handle, label in zip(*axis.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    labels = list(handles)
    figure.legend(
        [handles[label] for label in labels], labels, loc="lower center", ncol=min(len(labels), 5), frameon=False
    )
    if title:
        figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    return figure


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("curve", type=Path, help="learning_curve.csv of summarise_sweep.py")
    parser.add_argument("--output", type=Path, help="figure file (default: learning_curve.png next to the input)")
    parser.add_argument("--statistic", choices=("best", "mean"), default="best", help="y value of each point")
    parser.add_argument("--title", help="title of the figure")
    arguments = parser.parse_args(argv)
    output = arguments.output or arguments.curve.with_name("learning_curve.png")
    curve = pd.read_csv(arguments.curve)
    figure = plot(curve, arguments.statistic, arguments.title)
    figure.savefig(output, dpi=200)
    print(f"-> {output}")


if __name__ == "__main__":
    main()
