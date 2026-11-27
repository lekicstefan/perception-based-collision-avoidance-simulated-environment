from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from server.communication import protocol as P
from server.geometry.calibration import Calibration
from server.recording.debug_config import DebugConfig


class GroundRecorder:
    """Keeps some scans (ranges, labels, camera) for reports/ground_report.py."""

    def __init__(self, calibration: Calibration, calibration_json: dict, config: DebugConfig):
        self.calibration = calibration
        self.calibration_json = calibration_json
        self.config = config
        self.scans = 0
        self.t, self.ranges, self.labels, self.reasons, self.camera = [], [], [], [], []
        self.camera_format = None        # (width, height, format) of the kept camera frames

    def add(self, t: float, ranges: np.ndarray, labels: np.ndarray, reasons: np.ndarray, camera: P.CameraPayload | None) -> None:
        if self.scans % self.config.keep_every == 0 and len(self.t) < self.config.keep_max:
            self.t.append(t)
            self.ranges.append(np.array(ranges))
            self.labels.append(labels)       # not copied: the building stage relabels it in place, so the report shows buildings too
            self.reasons.append(reasons)
            self.camera.append(np.frombuffer(camera.data, dtype=np.uint8).copy() if camera is not None else np.zeros(0, np.uint8))
            if camera is not None:
                self.camera_format = (camera.width, camera.height, int(camera.format))
        self.scans += 1

    def save(self, run_dir: Path) -> None:
        if not self.t:
            return
        lc = self.calibration.lidar
        sizes = np.array([len(c) for c in self.camera])
        np.savez_compressed(run_dir / "ground_frames.npz", t=np.array(self.t), ranges=np.stack(self.ranges),
                            labels=np.stack(self.labels), reasons=np.stack(self.reasons), elevations_deg=lc.elevations_deg, azimuths_deg=lc.azimuths_deg,
                            mount=np.array([lc.mount.x, lc.mount.y, lc.mount.z]), camera_data=np.concatenate(self.camera),
                            camera_offsets=np.concatenate([[0], np.cumsum(sizes)]), camera_format=np.array(self.camera_format or (0, 0, 0)),
                            calibration=np.array(json.dumps(self.calibration_json)))
        print(f"ground: {self.scans} scans, {len(self.t)} kept. Report: python -m server.reports.ground_report {run_dir.parent.as_posix()}")