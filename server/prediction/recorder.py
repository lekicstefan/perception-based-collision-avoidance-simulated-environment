from __future__ import annotations

from pathlib import Path

import numpy as np

from server.prediction.risk_area import RiskArea
from server.recording.debug_config import DebugConfig


class RiskRecorder:
    """Keeps the risk areas of the same scans as the other recorders, for reports/ground_report.py."""

    def __init__(self, config: DebugConfig):
        self.config = config
        self.scans = 0
        self.t, self.rows = [], []

    def add(self, t: float, areas: list[RiskArea]) -> None:
        if self.scans % self.config.keep_every == 0 and len(self.t) < self.config.keep_max:
            self.t.append(t)
            self.rows.append(np.array([[a.id, *a.now, *a.later, *a.plain_now, *a.plain_later] for a in areas]).reshape(-1, 17))
        self.scans += 1

    def save(self, run_dir: Path) -> None:
        """One row per risk area: id, the box now (x0, y0, x1, y1), the box at the end of the horizon, and the same two boxes before the growth."""
        if self.t:
            np.savez_compressed(run_dir / "risk_frames.npz", t=np.array(self.t), rows=np.concatenate(self.rows),
                                counts=np.array([len(r) for r in self.rows]))