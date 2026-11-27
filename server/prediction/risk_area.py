from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RiskArea:
    """Where an object may be in the coming seconds, in the vehicle frame of this frame (x forward, y left). `now` and `later`
    are boxes (x0, y0, x1, y1) of the same size: the object now, and the object at the end of the horizon, both grown by the uncertainty of the speed
    on the side the object moves towards. In between the box moves in a straight line. The two plain boxes are the same before the growth."""
    id: int
    now: np.ndarray
    later: np.ndarray
    horizon_s: float
    plain_now: np.ndarray
    plain_later: np.ndarray


def outline(now: np.ndarray, later: np.ndarray) -> np.ndarray:
    """The two boxes joined by their tangent lines: the corners of the whole area, counter-clockwise."""
    corners = {(b[i], b[j]) for b in (now, later) for i in (0, 2) for j in (1, 3)}
    points = sorted(corners)
    lower, upper = _chain(points), _chain(points[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _chain(points: list) -> list:
    chain: list = []
    for p in points:
        while len(chain) >= 2 and _turn(chain[-2], chain[-1], p) <= 0:
            chain.pop()
        chain.append(p)
    return chain


def _turn(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])