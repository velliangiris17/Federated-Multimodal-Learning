"""Logging utilities for FMT training."""

import logging
import os
from datetime import datetime


def setup_logger(name: str, log_dir: str = "logs", level=logging.INFO) -> logging.Logger:
    """Configure logger with file and console handlers."""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    return logger


class MetricsTracker:
    """Tracks and logs training metrics across rounds/epochs."""

    def __init__(self):
        self.history = {}

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if k not in self.history:
                self.history[k] = []
            self.history[k].append(float(v))

    def get_best(self, metric: str, mode: str = "max") -> tuple:
        vals = self.history.get(metric, [])
        if not vals:
            return None, None
        if mode == "max":
            best_idx = int(__import__("numpy").argmax(vals))
        else:
            best_idx = int(__import__("numpy").argmin(vals))
        return best_idx, vals[best_idx]

    def summary(self) -> str:
        lines = ["Metrics Summary:"]
        for k, vals in self.history.items():
            lines.append(f"  {k}: last={vals[-1]:.4f}, best={max(vals):.4f}")
        return "\n".join(lines)
