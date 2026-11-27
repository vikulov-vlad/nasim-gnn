"""Backfill TensorBoard event files for runs trained without --tensorboard.

The JSONL logs hold every number the live logger would have written, so each run
gets exactly the same train/*, optimization/*, and validation/* scalars under
<run>/tensorboard/. Runs that already have events are left alone unless --force.

    python -m scripts.export_tensorboard            # every run under runs/
    python -m scripts.export_tensorboard runs/small-gatv2-seed0
"""

import argparse
import json
from pathlib import Path
import shutil

from nasim_gnn.tracking import TensorBoardLogger

LOGS = (("episodes.jsonl", "train"), ("optimization.jsonl", "optimization"),
        ("validation.jsonl", "validation"))


def find_runs(roots):
    for root in roots:
        if (root / "validation.jsonl").exists():
            yield root
        else:
            yield from sorted(path.parent for path in root.rglob("validation.jsonl"))


def export_run(run, force=False):
    target = run / "tensorboard"
    if target.exists():
        if not force:
            return "skip"
        shutil.rmtree(target)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    board = TensorBoardLogger(run, config, enabled=True)
    try:
        for name, prefix in LOGS:
            path = run / name
            if not path.exists():
                continue  # DQN runs have no optimization.jsonl
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                board.scalars(prefix, row["step"], row)
    finally:
        board.close()
    return "done"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path, default=[Path("runs")],
                        help="run directories or roots to search (default: runs/)")
    parser.add_argument("--force", action="store_true", help="rewrite existing tensorboard/ directories")
    args = parser.parse_args()
    counts = {"done": 0, "skip": 0}
    for run in find_runs(args.runs):
        status = export_run(run, args.force)
        counts[status] += 1
        print(f"{status.upper():4} {run}", flush=True)
    print(f"Exported {counts['done']} runs, skipped {counts['skip']} with existing events.")


if __name__ == "__main__":
    main()
