import numpy as np
from scipy.optimize import linear_sum_assignment

from server.tracking.config import TrackingConfig

FORBIDDEN = 1e6


def match(predicted: np.ndarray, pos_cov: np.ndarray, measured: np.ndarray, meas_cov: np.ndarray, gate_chi2: float) -> list[tuple[int, int]]:
    """One cluster for at most one track and the other way round, with the least total distance (the Hungarian method).
    The distance is squared and in units of the uncertainty: that of the prediction (pos_cov) plus that of the measurement
    (meas_cov), both 2 x 2 in the world frame. A pair further apart than the gate is never matched.
    Returns pairs of (track, cluster)."""
    if len(predicted) == 0 or len(measured) == 0:
        return []
    delta = measured[None, :, :] - predicted[:, None, :]
    s00 = pos_cov[:, None, 0, 0] + meas_cov[None, :, 0, 0]
    s01 = pos_cov[:, None, 0, 1] + meas_cov[None, :, 0, 1]
    s11 = pos_cov[:, None, 1, 1] + meas_cov[None, :, 1, 1]
    distance2 = (s11 * delta[..., 0] ** 2 - 2.0 * s01 * delta[..., 0] * delta[..., 1] + s00 * delta[..., 1] ** 2) / (s00 * s11 - s01 * s01)
    cost = np.where(distance2 <= gate_chi2, distance2, FORBIDDEN)
    rows, cols = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if cost[i, j] < FORBIDDEN]


def match_in_rounds(rounds: list[list[int]], predicted: np.ndarray, pos_cov: np.ndarray, measured: np.ndarray, meas_cov: np.ndarray,
                    gate_chi2: float) -> list[tuple[int, int]]:
    """The same matching, but in turns: the tracks of the first round (their indices) choose among all clusters, the tracks of the
    next round among the clusters that are left, and so on. A track of a later round never takes a cluster from an earlier one.
    Returns pairs of (track, cluster)."""
    pairs: list[tuple[int, int]] = []
    free = list(range(len(measured)))
    for tracks in rounds:
        for i, j in match(predicted[tracks], pos_cov[tracks], measured[free], meas_cov[free], gate_chi2):
            pairs.append((tracks[i], free[j]))
        used = {j for _, j in pairs}
        free = [j for j in free if j not in used]
    return pairs


def attach(leftover: list[int], box_min: np.ndarray, box_max: np.ndarray, centre: np.ndarray, extent: np.ndarray,
           matched_extent: np.ndarray, config: TrackingConfig) -> dict[int, int]:
    """Left-over clusters that are probably the missing part of a track: a track that matched a cluster spanning much
    less than it used to, or none at all, takes the left-over cluster that lies within its extent. This is how an object that
    was split in this frame stays one. Boxes are seen from above, centre is the predicted middle of every track in the
    same frame. Returns the track for every cluster that joins one."""
    joined = {}
    if len(centre) == 0:
        return joined
    lost_part = matched_extent < config.attach_fraction * extent
    for j in leftover:
        outside = _box_distance(centre, box_min[j], box_max[j]) - extent / 2.0
        outside[~lost_part] = np.inf
        i = int(np.argmin(outside))
        if outside[i] <= config.attach_margin_m:
            joined[j] = i
    return joined


def _box_distance(points: np.ndarray, box_min: np.ndarray, box_max: np.ndarray) -> np.ndarray:
    """Distance from every point to a rectangle, zero inside it."""
    d = np.maximum(np.maximum(box_min - points, points - box_max), 0.0)
    return np.hypot(d[:, 0], d[:, 1])