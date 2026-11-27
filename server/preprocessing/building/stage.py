from pathlib import Path

from server.geometry.calibration import Calibration
from server.input.lidar_geometry import LidarGeometry
from server.pipeline.frame import Frame
from server.preprocessing.building.config import BuildingConfig
from server.preprocessing.building.finder import BuildingFinder
from server.preprocessing.building.recorder import BuildingRecorder


class BuildingStage:
    name = "building"

    def __init__(self, calibration: Calibration, config: BuildingConfig):
        self.finder = BuildingFinder(LidarGeometry(calibration.lidar), config)
        self.recorder = BuildingRecorder()

    def process(self, frame: Frame) -> None:
        if frame.ground is None:
            return
        self.finder.mark(frame.image, frame.ground)        # relabels frame.ground in place
        self.recorder.add(frame.header.t, self.finder.links, self.finder.surfaces)

    def save(self, run_dir: Path) -> None:
        self.recorder.save(run_dir)