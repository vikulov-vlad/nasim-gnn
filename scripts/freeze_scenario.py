"""Save a generated NASim benchmark as a scenario snapshot."""

import argparse
from pathlib import Path

from nasim_gnn.scenario import freeze_scenario


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Set PYTHONHASHSEED=0 to reproduce the fixed benchmarks.")
    parser.add_argument("benchmark")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = freeze_scenario(args.benchmark, args.seed, args.output)
    print(f"Saved {args.output}\nSHA256: {digest}")


if __name__ == "__main__":
    main()
