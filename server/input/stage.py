from server.geometry.calibration import Calibration
from server.input.range_image_builder import RangeImageBuilder
from server.pipeline.frame import Frame


class RangeImageStage:
    name = "range_image"

    def __init__(self, calibration: Calibration):
        self.builder = RangeImageBuilder(calibration.lidar)

    def process(self, frame: Frame) -> None:
        if frame.bundle.lidar is not None:
            frame.image = self.builder.convert(frame.header, frame.bundle.lidar)