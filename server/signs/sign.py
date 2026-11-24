from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from server.signs.classes import NAMES, TARGET_KMH


@dataclass(frozen=True)
class Sign:
    """A road sign the sign stage has confirmed, as the later stages see it."""
    id: int
    label: int               # its class, see classes.py
    probability: float       # of the latest reading
    position: np.ndarray     # world x, y of the point of its cluster closest to the sensor
    x: float                 # the same point in the vehicle frame of this frame: ahead of the rear axle (m) ...
    y: float                 # ... and to the left
    seen: int                # readings that found it
    confirmed_t: float       # capture time of the data it was confirmed with

    @property
    def name(self) -> str:
        return NAMES[self.label]

    @property
    def target_kmh(self) -> int | None:
        """The speed to reach at the sign; None for a stop sign."""
        return TARGET_KMH.get(self.label)