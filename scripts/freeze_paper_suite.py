"""Generate and save a NASim benchmark suite with fixed network splits."""

import argparse
from pathlib import Path

from nasim_gnn.suite import create_suite


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--validation-count", type=int, default=40)
    parser.add_argument("--dev-count", type=int, default=12)
    parser.add_argument("--test-count", type=int, default=100)
    args = vars(parser.parse_args())
    print(create_suite(**args))
