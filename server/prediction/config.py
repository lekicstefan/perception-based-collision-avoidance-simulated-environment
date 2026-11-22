from dataclasses import dataclass


@dataclass(frozen=True)
class PredictionConfig:
    horizon_s: float             # how far ahead the movement of every object is followed
    max_speed_sigma_mps: float   # only objects whose speed is known better than this get a risk area
    min_speed_mps: float         # slower objects do not grow: the direction of such a movement is not reliable
    min_speed_sigmas: float      # an object only counts as moving if its speed is at least this many times its speed uncertainty along the movement
    speed_sigma_factor: float    # both boxes grow, on the side the object moves towards, by this many speed uncertainties times the horizon