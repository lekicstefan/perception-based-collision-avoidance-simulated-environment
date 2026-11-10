from dataclasses import dataclass


@dataclass(frozen=True)
class DebugConfig:
    keep_every: int       # every this many scans the ground labels, clusters and camera frame are kept for the report (logging only)
    keep_max: int