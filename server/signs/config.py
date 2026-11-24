from dataclasses import dataclass


@dataclass(frozen=True)
class SignsConfig:
    enabled: bool                # false: the stage is not built and no sign is looked for
    model_path: str              # the trained network, from server.signs.training.train
    asynchronous: bool           # true: the network runs in its own thread and its answers join the pipeline when they are ready; false: inside the frame (for tests)
    max_range_m: float           # only clusters whose nearest point is closer than this are looked at
    max_clusters: int            # at most this many clusters per frame, the nearest first
    z_low_m: float               # the crop of a cluster starts this high above the ground ...
    z_high_m: float              # ... and ends this high: a sign plate sits above the highest lidar hit of its pole
    min_probability: float       # a reading counts for a sign when its class has at least this probability
    link_probability: float      # a reading with at least this probability may share the range of a nearer cluster that shows the same sign
    confirm_frames: int          # a sign is confirmed after this many readings in a row with the same class
    overlap_fraction: float      # two crops show the same sign when this share of the smaller one lies inside the other
    link_radius_m: float         # a reading belongs to a remembered sign when its cluster is this close to it
    forget_s: float              # a sign that was not found for this long is forgotten
    max_side_offset_m: float     # a reading does not count for a cluster when the network sees the sign more than this far beside the cluster's box in the picture
    clearance_m: float           # the car's front must have reached the target speed / stand still this far in front of the sign
    stop_hold_s: float           # at a stop sign the car stays stopped this long, counted from standstill