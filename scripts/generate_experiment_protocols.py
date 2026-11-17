from __future__ import annotations

import argparse
from pathlib import Path

from classes.experiment_protocol import write_standard_collection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate open-loop real-experiment protocols for MicroPush residual dynamics data collection."
    )
    parser.add_argument(
        "--output-dir",
        default="action_data/residual_protocols",
        help="Directory for generated protocol workbooks and manifests.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=24.0,
        help="Camera/control frame rate used to convert segment durations into workbook rows.",
    )
    args = parser.parse_args()

    written = write_standard_collection(Path(args.output_dir), fps=args.fps)
    print("experiment protocols generated")
    for path in written:
        print(f"  {path}")


if __name__ == "__main__":
    main()
