from __future__ import annotations

from typing import NamedTuple

import numpy as np

from server.signs.classes import BACKGROUND


class Reading(NamedTuple):
    """What the network says about the crop of one cluster."""
    box: tuple[int, int, int, int]       # the crop in camera pixels: x0, y0, x1, y1
    position: np.ndarray                 # world x, y of the point of the cluster closest to the sensor
    range_m: float
    probabilities: np.ndarray            # one per class, the last is "not a sign"


class Group(NamedTuple):
    """The readings of one sign. A sign in front of a tree shows in the crop of the tree too: the group takes the position of the nearest one."""
    label: int
    probability: float                   # the best of its readings
    position: np.ndarray                 # of the nearest cluster
    range_m: float


def group_readings(readings: list[Reading], link_probability: float, overlap_fraction: float) -> list[Group]:
    """The signs in one picture. Only readings that give some sign at least link_probability count. The nearest of them starts a group, and every
    other reading with the same class whose crop overlaps its crop joins it."""
    found = [(r, int(np.argmax(r.probabilities[:BACKGROUND]))) for r in readings]
    found = sorted((f for f in found if f[0].probabilities[f[1]] >= link_probability), key=lambda f: f[0].range_m)
    taken = [False] * len(found)
    groups = []
    for i, (seed, label) in enumerate(found):
        if taken[i]:
            continue
        best = float(seed.probabilities[label])
        for j in range(i + 1, len(found)):
            other, other_label = found[j]
            if not taken[j] and other_label == label and _overlap(seed.box, other.box) >= overlap_fraction:
                taken[j] = True
                best = max(best, float(other.probabilities[label]))
        groups.append(Group(label, best, seed.position, seed.range_m))
    return groups


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """The area the two boxes share, as a share of the smaller box."""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))