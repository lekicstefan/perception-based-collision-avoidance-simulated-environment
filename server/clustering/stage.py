from pathlib import Path

from server.clustering.clusterer import Clusterer
from server.clustering.config import ClusteringConfig
from server.clustering.recorder import ClusterRecorder
from server.geometry.calibration import Calibration
from server.input.lidar_geometry import LidarGeometry
from server.pipeline.frame import Frame
from server.preprocessing.labels import OTHER
from server.recording.debug_config import DebugConfig


class ClusteringStage:
    name = "clustering"

    def __init__(self, calibration: Calibration, config: ClusteringConfig, debug: DebugConfig):
        self.clusterer = Clusterer(LidarGeometry(calibration.lidar), config)
        self.recorder = ClusterRecorder(debug)

    def process(self, frame: Frame) -> None:
        if frame.ground is None:
            return
        frame.cluster_labels, frame.clusters = self.clusterer.cluster(frame.image, frame.ground == OTHER)
        self.recorder.add(frame.header.t, frame.cluster_labels, frame.clusters)

    def save(self, run_dir: Path) -> None:
        self.recorder.save(run_dir)