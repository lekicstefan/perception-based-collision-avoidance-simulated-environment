from __future__ import annotations

from pathlib import Path

import numpy as np

from server.collision.collision import Collision
from server.collision.config import CollisionConfig
from server.recording.debug_config import DebugConfig


class CollisionRecorder:
    """Keeps the collisions of the same scans as the other recorders, for reports/ground_report.py."""

    def __init__(self, config: CollisionConfig, debug: DebugConfig):
        self.config = config
        self.debug = debug
        self.scans = 0
        self.t, self.rows = [], []

    def add(self, t: float, collisions: list[Collision]) -> None:
        if self.scans % self.debug.keep_every == 0 and len(self.t) < self.debug.keep_max:
            self.t.append(t)
            self.rows.append(np.array([[c.area.id, c.enter_s, c.leave_s, c.distance_m] for c in collisions]).reshape(-1, 4))
        self.scans += 1

    def save(self, run_dir: Path) -> None:
        """One row per collision: id, seconds until the first contact, seconds until the two have passed, metres the car drives until then.
        car is the collision box of the car (x0, y0, x1, y1), forward and to the left."""
        if self.t:
            c = self.config
            np.savez_compressed(run_dir / "collision_frames.npz", t=np.array(self.t), rows=np.concatenate(self.rows),
                                counts=np.array([len(r) for r in self.rows]), car=np.array([-c.car_rear_m, -c.car_half_width_m, c.car_front_m, c.car_half_width_m]))