from __future__ import annotations

import numpy as np

from server.communication import protocol as P
from server.geometry.calibration import MAX_RANGE_OR_SKY, NO_RETURN, RANGE_UNIT_M, LidarCalibration
from server.input.lidar_geometry import LidarGeometry
from server.input.range_image import CellState, RangeImage


class RangeImageBuilder:
    def __init__(self, lidar: LidarCalibration, max_range_m: float):
        self.lidar = lidar
        self.max_range_m = max_range_m
        self.geometry = LidarGeometry(lidar)

    def convert(self, h: P.Header, raw_ranges: np.ndarray) -> RangeImage:
        """raw_ranges: the uint16 range image of the bundle, (rows, cols)."""
        expected = (self.lidar.rows, self.lidar.cols)
        if raw_ranges.shape != expected:
            raise P.ProtocolError(f"LIDAR image is {raw_ranges.shape}, the calibration says {expected}")
        state = np.full(expected, CellState.VALID, dtype=np.uint8)
        state[raw_ranges == NO_RETURN] = CellState.NO_RETURN
        state[raw_ranges == MAX_RANGE_OR_SKY] = CellState.MAX_RANGE
        range_m = raw_ranges.astype(np.float32) * np.float32(RANGE_UNIT_M)
        state[range_m > self.max_range_m] = CellState.MAX_RANGE
        range_m[state != CellState.VALID] = np.nan
        return RangeImage(h.t, h.seq, h.pose, h.speed, h.yaw_rate, h.steering_angle, range_m, state)