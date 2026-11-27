import numpy as np

from server.geometry.frames import rotate_to_vehicle, rotate_to_world, world_to_vehicle
from server.prediction.config import PredictionConfig
from server.prediction.risk_area import RiskArea
from server.tracking.track import Track


def risk_area(track: Track, pose: tuple, config: PredictionConfig) -> RiskArea:
    """The area an object may take up while it keeps moving the way it moves now. The box of the object moves along its velocity for the
    horizon. Both the box now and the box at the end grow on the side the object moves towards, by the uncertainty of its speed."""
    centre = world_to_vehicle(track.position, pose)
    half = (track.box_max[:2] - track.box_min[:2]) / 2.0
    velocity, grow = _movement(track, pose, config)
    end = centre + velocity * config.horizon_s
    none = np.zeros(2)
    return RiskArea(track.id, _box(centre, half, grow), _box(end, half, grow), config.horizon_s, _box(centre, half, none), _box(end, half, none))


def _movement(track: Track, pose: tuple, config: PredictionConfig) -> tuple[np.ndarray, np.ndarray]:
    """The velocity to follow, and how far a box grows along x and y (the sign says on which side): the speed uncertainty along the movement,
    split by its direction. An object that moves slowly has no reliable direction and does not grow. An object whose speed is not
    clearly more than its uncertainty has no evidence of moving: it stays where it is and does not grow."""
    velocity = rotate_to_vehicle(track.velocity, pose)
    speed = float(np.hypot(velocity[0], velocity[1]))
    if speed < config.min_speed_mps:
        return velocity, np.zeros(2)
    direction = velocity / speed
    axes = rotate_to_world(np.eye(2), pose)                    # rows: the two axes of the car, in the world frame
    sigma = np.sqrt(direction @ axes @ track.velocity_cov @ axes.T @ direction)
    if speed < config.min_speed_sigmas * sigma:
        return np.zeros(2), np.zeros(2)
    return velocity, direction * (config.speed_sigma_factor * sigma * config.horizon_s)


def _box(centre: np.ndarray, half: np.ndarray, grow: np.ndarray) -> np.ndarray:
    low, high = centre - half + np.minimum(grow, 0.0), centre + half + np.maximum(grow, 0.0)
    return np.array([low[0], low[1], high[0], high[1]])