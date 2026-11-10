from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class Cluster:
    """What the next stages need to know about one cluster. Positions are in the vehicle frame (m)."""
    label: int               # its number in this frame, from 0; it means nothing in the next frame
    cells: int
    box_min: np.ndarray      # the smallest x, y and z of its points
    box_max: np.ndarray
    nearest: np.ndarray      # its point closest to the sensor
    nearest_range_m: float


class Stats(NamedTuple):
    """One row per cluster."""
    cells: np.ndarray
    box_min: np.ndarray
    box_max: np.ndarray
    nearest: np.ndarray
    nearest_range_m: np.ndarray


def measure(labels: np.ndarray, points: np.ndarray, ranges: np.ndarray) -> Stats:
    """The numbers of every cluster, rows in label order. The labels run from 0 without gaps and at least one cell is used."""
    used = labels >= 0
    group, pts, rng = labels[used], points[used], ranges[used]
    order = np.lexsort((rng, group))                         # cluster by cluster, the nearest cell first
    group, pts, rng = group[order], pts[order], rng[order]
    starts = np.flatnonzero(np.concatenate([[True], group[1:] != group[:-1]]))
    return Stats(np.diff(np.append(starts, len(group))), np.minimum.reduceat(pts, starts, axis=0),
                 np.maximum.reduceat(pts, starts, axis=0), pts[starts], rng[starts])


def finish(labels: np.ndarray, group: np.ndarray, objects: Stats, min_extent_m: float) -> tuple[np.ndarray, list[Cluster]]:
    """Drops the objects that span less than min_extent_m, numbers the rest from 0 and describes each.
    group tells which object every first-round cluster belongs to. Dropped cells become -1."""
    keep = np.linalg.norm(objects.box_max - objects.box_min, axis=1) >= min_extent_m
    new_label = np.where(keep, np.cumsum(keep) - 1, -1)
    used = labels >= 0
    numbered = np.full_like(labels, -1)
    numbered[used] = new_label[group[labels[used]]]
    clusters = [Cluster(int(new_label[i]), int(objects.cells[i]), objects.box_min[i], objects.box_max[i],
                        objects.nearest[i], float(objects.nearest_range_m[i])) for i in np.flatnonzero(keep)]
    return numbered, clusters