"""Export a fit saved by the CNN parity script."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from touchwood.torch_export import export_saved_fit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--calibration-taps", type=int, default=500, help="maximum number of fit taps for calibration")
    arguments = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = export_saved_fit(
            arguments.fit_directory, arguments.output_directory, calibration_taps=arguments.calibration_taps
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
