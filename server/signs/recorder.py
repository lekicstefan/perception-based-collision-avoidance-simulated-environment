from __future__ import annotations

from pathlib import Path

import numpy as np

from server.recording.debug_config import DebugConfig
from server.signs.sign import Sign
from server.signs.worker import Result


class SignRecorder:
    """Keeps the confirmed signs of the same scans as the other recorders, and what the network did with every picture, for reports/sign_report.py."""

    def __init__(self, config: DebugConfig):
        self.config = config
        self.scans = 0
        self.t, self.rows = [], []
        self.jobs: list[list[float]] = []

    def add(self, t: float, signs: list[Sign], newly: set[int]) -> None:
        if self.scans % self.config.keep_every == 0 and len(self.t) < self.config.keep_max:
            self.t.append(t)
            self.rows.append(np.array([[s.id, s.label, s.x, s.y, s.probability, s.id in newly, s.seen, s.confirmed_t] for s in signs]).reshape(-1, 8))
        self.scans += 1

    def add_job(self, result: Result, lag_frames: int) -> None:
        if len(self.jobs) < self.config.keep_max * 4:
            self.jobs.append([result.job.t, len(result.job.items), result.ms, lag_frames, result.error is not None])

    def save(self, run_dir: Path) -> None:
        """sign_frames.npz, one row per confirmed sign: id, class, x and y in the vehicle frame of the scan, probability, confirmed in this scan (1 or 0),
        readings so far, capture time of its confirmation. sign_jobs.npz, one row per picture that was read: capture time, crops, ms, frames until
        its answer joined the pipeline, failed (1 or 0)."""
        if self.t:
            np.savez_compressed(run_dir / "sign_frames.npz", t=np.array(self.t), rows=np.concatenate(self.rows), counts=np.array([len(r) for r in self.rows]))
        if self.jobs:
            np.savez_compressed(run_dir / "sign_jobs.npz", rows=np.array(self.jobs))