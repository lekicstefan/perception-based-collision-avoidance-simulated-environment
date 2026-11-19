from pathlib import Path

import numpy as np

from server.geometry.calibration import Calibration
from server.input.lidar_geometry import LidarGeometry
from server.pipeline.frame import Frame
from server.recording.debug_config import DebugConfig
from server.tracking.config import TrackingConfig
from server.tracking.edges import find_edges
from server.tracking.recorder import TrackRecorder
from server.tracking.tracker import Tracker


class TrackingStage:
    name = "tracking"

    def __init__(self, calibration: Calibration, config: TrackingConfig, debug: DebugConfig):
        self.geometry = LidarGeometry(calibration.lidar)
        self.config = config
        self.tracker = Tracker(config)
        self.recorder = TrackRecorder(debug)

    def process(self, frame: Frame) -> None:
        if frame.cluster_labels is None:
            return
        img = frame.image
        edges = None
        if frame.clusters:
            edges = find_edges(frame.cluster_labels, img.range_m.astype(np.float64), self.geometry.points_vehicle(img)[..., :2], self.config)
        frame.tracks, frame.ended_tracks = self.tracker.update(frame.header.t, img.pose, frame.clusters, edges)
        self.recorder.add(frame.header.t, frame.tracks, img.pose)

    def save(self, run_dir: Path) -> None:
        self.recorder.save(run_dir)