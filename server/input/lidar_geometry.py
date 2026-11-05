from __future__ import annotations

import numpy as np

from server.geometry.calibration import LidarCalibration
from server.input.range_image import RangeImage


class LidarGeometry:
    """Fixed tables of the calibrated sensor, built once and reused for every scan."""

    def __init__(self, lidar: LidarCalibration):
        self.rows, self.cols = lidar.rows, lidar.cols
        self.max_range_m = lidar.max_range_m
        d_sensor = lidar.directions()                                   # (rows, cols, 3), sensor body frame
        self.origin = lidar.mount.translation()                         # sensor position in the vehicle frame
        self.dirs_vehicle = d_sensor @ lidar.mount.rotation().T         # (rows, cols, 3), unit vectors, vehicle frame
        # angle (rad) between the rays of neighbouring cells
        self.alpha_h = self._angle(d_sensor[:, :-1], d_sensor[:, 1:])   # (rows, cols - 1): cell (r, c) and (r, c + 1)
        self.alpha_v = self._angle(d_sensor[:-1], d_sensor[1:])         # (rows - 1, cols): cell (r, c) and (r + 1, c)

    @staticmethod
    def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.arccos(np.clip(np.einsum("...i,...i->...", a, b), -1.0, 1.0))

    def points_vehicle(self, img: RangeImage) -> np.ndarray:
        """3D point of every cell in the vehicle frame, shape (rows, cols, 3). NaN where the cell has no return."""
        return self.origin + img.range_m[..., None].astype(np.float64) * self.dirs_vehicle