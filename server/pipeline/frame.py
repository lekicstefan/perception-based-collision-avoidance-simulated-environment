from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from server.communication import protocol as P
from server.input.range_image import RangeImage


@dataclass
class Frame:
    """What travels through the pipeline: each stage reads what the earlier ones filled in and fills in its own part."""
    header: P.Header
    bundle: P.Bundle
    image: RangeImage | None = None            # input
    ground: np.ndarray | None = None           # preprocessing: label per cell (see labels.py); buildings replace some OTHER cells
    risks: dict[int, float] = field(default_factory=dict)    # danger assessment: object id -> stop position (odometer, m) seen in this frame
    removed: set[int] = field(default_factory=set)           # danger assessment: object ids whose message is dropped now
    message: P.StopMessage | None = None       # output: the one message sent to the car