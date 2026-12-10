"""Result files with test scores for `rf` and `logreg` on features that are standardised per session.

    uv run python scripts/standardised_scores.py --data data/raw --test-session 20261208_table1_s2 \
        --output ~/sweep-standardised-test-s2 --workers 8

The script runs the units of `sweep.py` for one configuration: boards A, B and C, microphone and IMU,
handcrafted features and time differences, 4 x 2 zones, knuckle taps (`finger=knuckle` for session 1).
Without `--test-session`, it runs the cross-validation of the sweep. Give `--data` with one session only
for this case. The result files have the format of `sweep.py --save-scores`.

One difference to the sweep: each feature column is standardised in each session with the mean and the
standard deviation of that session, without labels. The statistics also use the test taps (transductive
setting). The CNN does not use these features, so the script does not run it.
"""

import os

# Set one thread per worker before NumPy and scikit-learn load.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

from touchwood import sweep as S

BOARDS = ("A", "B", "C")
MODELS = ("rf", "logreg")


def standardise_per_session(matrix: np.ndarray, sessions: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Standardise the columns of `rows` in each session with the statistics of that session.

    A constant column gets the scale 1. NaN values stay NaN. Rows outside `rows` do not change.
    """
    out = np.array(matrix, dtype=float, copy=True)
    for session in np.unique(sessions[rows]):
        members = rows[sessions[rows] == session]
        block = out[members]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a column without a finite value
            mean = np.nan_to_num(np.nanmean(block, axis=0))
            scale = np.nan_to_num(np.nanstd(block, axis=0))
        scale[scale <= 1e-12] = 1.0
        out[members] = (block - mean) / scale
    return out


class StandardisedDataset(S.Dataset):
    """A dataset whose handcrafted features are standardised per session."""

    def for_configuration(self, configuration: S.Configuration) -> S.ConfigurationData:
        data = super().for_configuration(configuration)
        data.matrix = standardise_per_session(data.matrix, self.sessions, data.rows)
        return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="recordings root")
    parser.add_argument("--output", type=Path, required=True, help="folder of the result files")
    parser.add_argument("--test-session", help="test on this session and train on the other sessions")
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args(argv)
    raw, labels = S.load_raw(arguments.data)
    # The alias is an error if no tap has the condition `finger` (session 2 alone).
    aliases = {"finger": "knuckle"} if "finger" in raw.get("condition", ()) else {}
    dataset = StandardisedDataset(
        raw, labels, source=arguments.data, conditions=("knuckle",), condition_aliases=aliases
    )
    if arguments.test_session is None and len(np.unique(dataset.sessions)) > 1:
        parser.error("the cross-validation needs --data with one session only")
    plan = S.Plan(test_session=arguments.test_session, save_scores=True)
    configurations = [S.Configuration(BOARDS, "both", True, (4, 2), model) for model in MODELS]
    units = S.build_units(configurations, plan, dataset)
    report = S.run(dataset, units, plan, arguments.output, workers=arguments.workers)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
