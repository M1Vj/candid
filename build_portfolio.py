#!/usr/bin/env python3
"""Export the reviewed portfolio without regenerating claims from old results."""

import argparse
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        metavar="PATH",
        type=Path,
        help="write to a new file instead of stdout; never overwrite an existing file",
    )
    args = parser.parse_args()

    source = Path(__file__).with_name("PORTFOLIO.md")
    try:
        portfolio = source.read_bytes()
        if args.output is None:
            sys.stdout.buffer.write(portfolio)
        else:
            with args.output.open("xb") as output:
                output.write(portfolio)
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
