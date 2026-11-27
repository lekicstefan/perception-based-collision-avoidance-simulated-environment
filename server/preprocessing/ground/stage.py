from pathlib import Path

from server.geometry.calibration import Calibration
from server.input.lidar_geometry import LidarGeometry
from server.pipeline.frame import Frame
from server.preprocessing.ground.config import GroundConfig
from server.preprocessing.ground.recorder import GroundRecorder
from server.preprocessing.ground.remover import GroundRemover
from server.recording.debug_config import DebugConfig


class GroundStage:
    name = "ground"

    def __init__(self, calibration: Calibration, calibration_json: dict, config: GroundConfig, debug: DebugConfig):
        self.remover = GroundRemover(LidarGeometry(calibration.lidar), config)
        self.recorder = GroundRecorder(calibration, calibration_json, debug)

    def process(self, frame: Frame) -> None:
        if frame.image is None:
            return
        frame.ground = self.remover.classify(frame.image)
        self.recorder.add(frame.header.t, frame.bundle.lidar, frame.ground, self.remover.reasons, frame.bundle.camera)

    def save(self, run_dir: Path) -> None:
        self.recorder.save(run_dir)