from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from server.clustering.clusters import Cluster
from server.collision.collision import Collision
from server.communication import protocol as P
from server.input.range_image import RangeImage
from server.prediction.risk_area import RiskArea
from server.signs.sign import Sign
from server.tracking.track import Track


@dataclass
class Frame:
    """What travels through the pipeline: each stage reads what the earlier ones filled in and fills in its own part."""
    header: P.Header
    bundle: P.Bundle
    image: RangeImage | None = None            # input
    ground: np.ndarray | None = None           # preprocessing: label per cell (see labels.py); buildings replace some OTHER cells
    cluster_labels: np.ndarray | None = None   # clustering: the cluster number of every cell, -1 for cells in no cluster
    clusters: list[Cluster] = field(default_factory=list)    # clustering: one card per cluster
    signs: list[Sign] = field(default_factory=list)          # signs: the road signs found so far that are confirmed
    tracks: list[Track] = field(default_factory=list)        # tracking: the tracked objects
    ended_tracks: set[int] = field(default_factory=set)      # tracking: ids of the tracks that ended in this frame
    risk_areas: list[RiskArea] = field(default_factory=list)   # track prediction: where each confirmed object may be in the coming seconds
    collisions: list[Collision] = field(default_factory=list)  # collision prediction: the objects whose path meets the path of the car
    risks: dict[int, float] = field(default_factory=dict)    # response decision: object id -> stop position (odometer, m) seen in this frame
    removed: set[int] = field(default_factory=set)           # response decision: object ids whose message is dropped now
    message: P.StopMessage | None = None       # output: the one message sent to the car
    sign_message: P.SignMessage | None = None  # sign response: the sign the car has to react to, if any