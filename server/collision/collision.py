from dataclasses import dataclass

from server.prediction.risk_area import RiskArea


@dataclass(frozen=True)
class Collision:
    """An object whose path meets the path of the car, if both keep going as they are."""
    area: RiskArea       # the path of the object
    enter_s: float       # seconds from now until the first contact
    leave_s: float       # seconds from now until the two have passed each other
    distance_m: float    # how far the car drives until the first contact