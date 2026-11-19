import numpy as np


def predict(state: np.ndarray, cov: np.ndarray, dt: float, accel_sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Moves a track forward by dt with its velocity. state is x, y, vx, vy. The uncertainty grows: a velocity can change by
    accel_sigma per second (a constant acceleration is assumed to be random)."""
    f = np.eye(4)
    f[0, 2] = f[1, 3] = dt
    q = accel_sigma ** 2 * np.array([[dt ** 4 / 4, 0, dt ** 3 / 2, 0],
                                     [0, dt ** 4 / 4, 0, dt ** 3 / 2],
                                     [dt ** 3 / 2, 0, dt ** 2, 0],
                                     [0, dt ** 3 / 2, 0, dt ** 2]])
    return f @ state, f @ cov @ f.T + q


def update(state: np.ndarray, cov: np.ndarray, measured_xy: np.ndarray, noise_cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Corrects a track with a measured position. noise_cov (2 x 2, world frame) says how far off it may be in each direction.
    This is also where the velocity is learned: along a direction where the measurement says nothing, it learns nothing."""
    s = cov[:2, :2] + noise_cov
    gain = cov[:, :2] @ np.linalg.inv(s)
    state = state + gain @ (measured_xy - state[:2])
    cov = cov - gain @ cov[:2, :]
    return state, (cov + cov.T) / 2.0