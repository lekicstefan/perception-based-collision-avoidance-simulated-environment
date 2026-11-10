from dataclasses import dataclass


@dataclass(frozen=True)
class InputConfig:
    max_range_m: float    # returns farther than this are treated as "nothing hit" by every later stage