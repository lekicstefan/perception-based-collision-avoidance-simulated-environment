from __future__ import annotations

from pathlib import Path

import numpy as np

from server.geometry.frames import rotate_to_vehicle, world_to_vehicle
from server.recording.debug_config import DebugConfig
from server.tracking.track import Track


class TrackRecorder:
    """Keeps the tracks of the same scans as the other recorders, for reports/ground_report.py."""

    def __init__(self, config: DebugConfig):
        self.config = config
        self.scans = 0
        self.t, self.rows = [], []

    def add(self, t: float, tracks: list[Track], pose: tuple) -> None:
        if self.scans % self.config.keep_every == 0 and len(self.t) < self.config.keep_max:
            self.t.append(t)
            self.rows.append(self._rows(tracks, pose))
        self.scans += 1

    def save(self, run_dir: Path) -> None:
        if self.t:
            np.savez_compressed(run_dir / "track_frames.npz", t=np.array(self.t), rows=np.concatenate(self.rows),
                                counts=np.array([len(r) for r in self.rows]))

    @staticmethod
    def _rows(tracks: list[Track], pose: tuple) -> np.ndarray:
        """One row per track, in the vehicle frame of the scan: id, x, y, vx, vy, confirmed, static, misses, kind, extent, speed sigma.
        The velocity is the speed of the object itself, written in the axes of the car."""
        if not tracks:
            return np.zeros((0, 11))
        position = world_to_vehicle(np.array([t.position for t in tracks]), pose)
        velocity = rotate_to_vehicle(np.array([t.velocity for t in tracks]), pose)
        flags = np.array([[t.id, t.confirmed, t.static, t.misses, t.kind, t.extent_m, t.speed_sigma_mps] for t in tracks], dtype=float)
        return np.column_stack([flags[:, 0], position, velocity, flags[:, 1:]])