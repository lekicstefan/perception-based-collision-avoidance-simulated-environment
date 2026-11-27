from server.geometry.calibration import Calibration
from server.input.config import InputConfig
from server.input.range_image_builder import RangeImageBuilder
from server.pipeline.frame import Frame


class RangeImageStage:
    name = "range_image"

    def __init__(self, calibration: Calibration, config: InputConfig):
        self.builder = RangeImageBuilder(calibration.lidar, config.max_range_m)

    def process(self, frame: Frame) -> None:
        if frame.bundle.lidar is not None:
            frame.image = self.builder.convert(frame.header, frame.bundle.lidar)