from __future__ import annotations

from pathlib import Path

import numpy as np

from server.clustering.clusters import Cluster
from server.recording.debug_config import DebugConfig


class ClusterRecorder:
    """Keeps the cluster numbers and cards of the same scans as GroundRecorder, for reports/ground_report.py."""

    def __init__(self, config: DebugConfig):
        self.config = config
        self.scans = 0
        self.t, self.labels, self.cards = [], [], []

    def add(self, t: float, labels: np.ndarray, clusters: list[Cluster]) -> None:
        if self.scans % self.config.keep_every == 0 and len(self.t) < self.config.keep_max:
            self.t.append(t)
            self.labels.append(labels.astype(np.int16))
            self.cards.append(self._rows(clusters))
        self.scans += 1

    def save(self, run_dir: Path) -> None:
        if self.t:
            np.savez_compressed(run_dir / "object_frames.npz", t=np.array(self.t), ids=np.stack(self.labels),
                                summaries=np.concatenate(self.cards), summary_counts=np.array([len(c) for c in self.cards]))

    @staticmethod
    def _rows(clusters: list[Cluster]) -> np.ndarray:
        """One row per cluster: number, cells, centre of the box, its two corners, distance of the nearest point."""
        rows = [[c.label, c.cells, *((c.box_min + c.box_max) / 2), *c.box_min, *c.box_max, c.nearest_range_m] for c in clusters]
        return np.array(rows, dtype=float).reshape(-1, 12)