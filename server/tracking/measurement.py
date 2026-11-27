from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from server.tracking.config import TrackingConfig
from server.tracking.edges import Edges


class Measurement(NamedTuple):
    centre: np.ndarray       # the middle of the object seen from above, in the vehicle frame
    cov: np.ndarray          # 2 x 2, in the vehicle frame: how far off the centre may be, in each direction
    width_m: float | None    # the distance between its edges, when both are real
    kind: int                # real edges used: 2 both, 1 one, 0 none (the nearest point stands in)


def measure_group(edges: Edges, members: list[int], nearest_xy: np.ndarray, nearest_range_m: float,
                  width_memory: float | None, config: TrackingConfig) -> Measurement:
    """The middle of an object, from its outermost edges that are real. The clusters in `members` together are the object.
    With two real edges it is halfway between them. With one it is half the width from it, using the width the track saw
    between two real edges; with no such width the visible width is used, and the measurement is much less sure, because
    it grows as more of the object comes into view. With none the nearest point stands in: its distance from the visible
    surface (the line between the edges) is real, but where it is along the surface says nothing (it slides along a wall as the
    car drives), so that is very uncertain."""
    first = members[int(np.argmin(edges.first_col[members]))]
    last = members[int(np.argmax(edges.last_col[members]))]
    left, right = edges.left[first], edges.right[last]
    left_real, right_real = bool(edges.left_real[first]), bool(edges.right_real[last])
    visible = float(np.hypot(right[0] - left[0], right[1] - left[1]))
    to_right = (right - left) / visible if visible > 0.05 else _towards_right(left)
    noise = config.sigma_per_range_m * nearest_range_m
    if left_real and right_real:
        return Measurement((left + right) / 2.0, _isotropic(config.sigma_both_edges_m + noise), visible, 2)
    if left_real or right_real:
        if width_memory is not None and width_memory >= visible:
            width, sigma = width_memory, config.sigma_one_edge_m + noise
        else:
            width, sigma = visible, config.sigma_one_edge_m + config.no_edge_across_fraction * visible + noise
        centre = left + to_right * width / 2.0 if left_real else right - to_right * width / 2.0
        return Measurement(centre, _isotropic(sigma), None, 1)
    nearest = np.array(nearest_xy, dtype=float)
    across_surface = config.sigma_no_edge_m + noise
    along_surface = across_surface + config.no_edge_across_fraction * visible
    return Measurement(nearest, _stretched(to_right, along_surface, across_surface), None, 0)


def _isotropic(sigma: float) -> np.ndarray:
    return sigma ** 2 * np.eye(2)


def _stretched(direction: np.ndarray, long_sigma: float, short_sigma: float) -> np.ndarray:
    """The covariance of a point that is off by `long_sigma` along the unit vector `direction` and `short_sigma` at a right angle to it."""
    n = np.array([-direction[1], direction[0]])
    return long_sigma ** 2 * np.outer(direction, direction) + short_sigma ** 2 * np.outer(n, n)


def _towards_right(point: np.ndarray) -> np.ndarray:
    """The direction across the line of sight from the sensor to the point, pointing to the right."""
    bearing = math.atan2(point[1], point[0])
    return np.array([math.sin(bearing), -math.cos(bearing)])