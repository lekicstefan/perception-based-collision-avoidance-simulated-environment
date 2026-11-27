from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class CellState(IntEnum):
    NO_RETURN = 0
    VALID = 1
    MAX_RANGE = 2


@dataclass(frozen=True, eq=False)
class RangeImage:
    t: float                       # capture time (s)
    seq: int                       # sequence number of the LIDAR message
    pose: tuple                    # ego pose at capture: x, y, z, yaw, pitch, roll (start frame)
    speed: float                   # m/s
    yaw_rate: float                # rad/s
    steering_angle: float          # rad
    range_m: np.ndarray            # float32 (rows, cols), NaN unless state == VALID
    state: np.ndarray              # uint8 (rows, cols), values of CellState

    @property
    def shape(self) -> tuple:
        return self.range_m.shape

    @property
    def valid(self) -> np.ndarray:
        return self.state == CellState.VALID

    def counts(self) -> dict:
        return {s.name.lower(): int(np.count_nonzero(self.state == s)) for s in CellState}