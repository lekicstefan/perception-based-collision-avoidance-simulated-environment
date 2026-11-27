from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Track:
    """One tracked object as the later stages see it. Position and velocity are in the world (start) frame."""
    id: int                  # stays the same as long as the track lives
    position: np.ndarray     # x, y of the middle of the object
    velocity: np.ndarray     # vx, vy in m/s, the speed of the object itself (the speed of the car is removed)
    speed_sigma_mps: float   # how sure the speed is: smaller is surer
    velocity_cov: np.ndarray # the uncertainty of the velocity in full: 2 x 2, world frame
    confirmed: bool          # seen in enough frames to count as an object
    static: bool             # not moving, with strong evidence; an object that moves is never static
    misses: int              # frames in a row without a matching cluster: then the track is only extrapolated
    age: int                 # frames since it started
    extent_m: float          # how big the object has been seen, seen from above
    box_min: np.ndarray      # the box of the clusters of the latest match ...
    box_max: np.ndarray
    nearest: np.ndarray      # ... and its point closest to the sensor, in the vehicle frame of the frame it was seen in
    kind: int                # real edges in the latest measurement: 2 both, 1 one, 0 none

    @property
    def speed(self) -> float:
        return float(np.hypot(self.velocity[0], self.velocity[1]))