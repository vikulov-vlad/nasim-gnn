"""Optional TensorBoard event logging that mirrors the JSONL logs of a run.

The JSONL files remain the record of truth; TensorBoard is a live view of the same
numbers. The logger is a no-op unless enabled, so the ``tensorboard`` package stays
an optional dependency.
"""

from dataclasses import asdict, is_dataclass
import json

# Static validation fields that would only draw flat lines.
SKIPPED_KEYS = frozenset({"step", "scenario", "fully_obs", "max_steps", "filter_actions",
                          "scenario_sha256", "episodes", "seed_start", "network_id"})


class TensorBoardLogger:
    def __init__(self, output, config, enabled=False):
        """config is a Config or the plain dict from config.json (for backfilling old runs)."""
        self.writer = None
        if not enabled:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as error:
            raise ImportError("TensorBoard logging needs the optional tensorboard package "
                              "(pip install tensorboard)") from error
        self.writer = SummaryWriter(str(output / "tensorboard"))
        config = asdict(config) if is_dataclass(config) else config
        self.writer.add_text("config", "```\n" + json.dumps(config, indent=2) + "\n```")

    def scalars(self, prefix, step, values):
        """Log every numeric field of a JSONL row; None (no loss yet) and non-scalars are skipped."""
        if self.writer is None:
            return
        for key, value in values.items():
            if key in SKIPPED_KEYS or value is None or isinstance(value, (str, list, tuple, dict)):
                continue
            self.writer.add_scalar(f"{prefix}/{key}", float(value), step)

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
