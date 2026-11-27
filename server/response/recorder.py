from __future__ import annotations

from pathlib import Path

import numpy as np

from server.recording.debug_config import DebugConfig
from server.response.pool import Entry


class ResponseRecorder:
    """Keeps the message pool of the same scans as the other recorders, for reports/ground_report.py."""

    def __init__(self, config: DebugConfig):
        self.config = config
        self.scans = 0
        self.t, self.rows = [], []

    def add(self, t: float, entries: dict[int, Entry], speed: float, odometer: float) -> None:
        if self.scans % self.config.keep_every == 0 and len(self.t) < self.config.keep_max:
            self.t.append(t)
            self.rows.append(np.array([self._row(oid, e, speed, odometer) for oid, e in entries.items()]).reshape(-1, 5))
        self.scans += 1

    def save(self, run_dir: Path) -> None:
        """One row per message in the pool: id, frames in a row with a collision, active (1 or 0), metres from the car to its stop position,
        and the braking (m/s^2) that stop position needs at the speed of the car (99 when nothing is left)."""
        if self.t:
            np.savez_compressed(run_dir / "response_frames.npz", t=np.array(self.t), rows=np.concatenate(self.rows),
                                counts=np.array([len(r) for r in self.rows]))

    @staticmethod
    def _row(oid: int, e: Entry, speed: float, odometer: float) -> list[float]:
        remaining = e.stop - odometer
        needed = min(speed * speed / (2.0 * remaining), 99.0) if remaining > 0.0 else 99.0
        return [oid, e.count, e.active, remaining, needed]