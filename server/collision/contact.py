import numpy as np

from server.collision.config import CollisionConfig
from server.prediction.risk_area import RiskArea


def contact_window(area: RiskArea, speed: float, config: CollisionConfig) -> tuple[float, float] | None:
    """When the box of the object and the box of the car overlap, in seconds from now, or None if they never do within the horizon.
    Seen from the car, the car stands still and the object moves at its own velocity minus the car's: a box moving in a straight line
    against a box that stands still, which is solved on each axis separately."""
    low, high = area.now[:2], area.now[2:]
    relative = (area.later[:2] - area.now[:2]) / area.horizon_s - np.array([speed, 0.0])
    car_low = np.array([-config.car_rear_m, -config.car_half_width_m]) - config.margin_m
    car_high = np.array([config.car_front_m, config.car_half_width_m]) + config.margin_m
    enter, leave = 0.0, area.horizon_s
    for i in range(2):
        if abs(relative[i]) < 1e-9:
            if not (low[i] < car_high[i] and high[i] > car_low[i]):
                return None
            continue
        t1, t2 = (car_low[i] - high[i]) / relative[i], (car_high[i] - low[i]) / relative[i]
        enter, leave = max(enter, min(t1, t2)), min(leave, max(t1, t2))
    return (enter, leave) if enter <= leave else None