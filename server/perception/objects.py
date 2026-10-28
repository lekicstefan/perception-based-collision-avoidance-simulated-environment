from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from server.perception.ground import OTHER
from server.perception.range_image import LidarGeometry, RangeImage

SUMMARY_COLUMNS = ["id", "cells", "x", "y", "z", "x_min", "y_min", "z_min", "x_max", "y_max", "z_max", "nearest"]


@dataclass(frozen=True)
class ObjectConfig:
    surface_angle_deg: float    # two neighbouring cells are on one surface if the angle between the line of sight and the line joining them is at least this
    max_link_m: float           # ... and they are at most this far apart
    bridge_cells: int           # cells this many steps further out (horizontally and vertically) are neighbours too, so a single missing cell does not split an object
    merge_gap_m: float          # two clusters are merged if cells of them are closer than this plus ...
    merge_angle_deg: float      # ... the distance between two beams this far apart at the range of the cell
    min_cells: int              # a cluster with fewer cells is noise


class ObjectClusterer:
    def __init__(self, geometry: LidarGeometry, config: ObjectConfig):
        self.config = config
        rows, cols = geometry.rows, geometry.cols
        self.shape = (rows, cols)
        self.dirs = geometry.dirs_vehicle.reshape(-1, 3)
        self.origin = geometry.origin
        self.summary = np.zeros((0, len(SUMMARY_COLUMNS)))      # of the last scan
        index = np.arange(rows * cols).reshape(rows, cols)
        offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
        offsets += [(0, k) for k in range(2, config.bridge_cells + 2)] + [(k, 0) for k in range(2, config.bridge_cells + 2)]
        self.pairs = []        # for every offset: the cells of all pairs of that offset, and the angle between their lines of sight
        for di, dj in offsets:
            a = index[:rows - di, max(0, -dj):cols - max(0, dj)].ravel()
            b = index[di:, max(0, dj):cols - max(0, -dj)].ravel()
            cos_a = np.clip(np.einsum("ij,ij->i", self.dirs[a], self.dirs[b]), -1.0, 1.0)
            self.pairs.append((a, b, cos_a, np.sqrt(1.0 - cos_a * cos_a)))

    def cluster(self, img: RangeImage, labels: np.ndarray) -> np.ndarray:
        """Object id of every cell, shape (rows, cols): 0, 1, 2 ... for the cells of the objects, -1 for every other cell."""
        c = self.config
        rows, cols = self.shape
        n_all = rows * cols
        valid = img.valid
        r = np.where(valid, img.range_m, 0.0).astype(np.float64).ravel()
        member = (valid & (labels == OTHER)).ravel()
        ids = np.full(n_all, -1, dtype=np.int32)
        self.summary = np.zeros((0, len(SUMMARY_COLUMNS)))
        cells = np.flatnonzero(member)
        if len(cells) == 0:
            return ids.reshape(rows, cols)

        # 1. links between neighbouring cells
        tan_surface = np.tan(np.radians(c.surface_angle_deg))
        linked_a, linked_b = [], []
        for a, b, cos_a, sin_a in self.pairs:
            both = member[a] & member[b]
            a, b, cos_a, sin_a = a[both], b[both], cos_a[both], sin_a[both]
            r1, r2 = r[a], r[b]
            near, far = np.minimum(r1, r2), np.maximum(r1, r2)
            same = (near * sin_a >= tan_surface * (far - near * cos_a)) & (r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * cos_a <= c.max_link_m ** 2)
            linked_a.append(a[same])
            linked_b.append(b[same])
        linked_a, linked_b = np.concatenate(linked_a), np.concatenate(linked_b)
        _, component = connected_components(csr_matrix((np.ones(len(linked_a)), (linked_a, linked_b)), shape=(n_all, n_all)), directed=False)
        cluster = np.unique(component[cells], return_inverse=True)[1]           # cluster of every member cell
        points = self.origin + r[cells, None] * self.dirs[cells]

        # 2. merge clusters that are close
        n_cluster = int(cluster.max()) + 1
        if n_cluster > 1:
            reach = c.merge_gap_m + r[cells] * np.radians(c.merge_angle_deg)
            k = min(8, len(cells))
            dist, neighbour = cKDTree(points).query(points, k=k, distance_upper_bound=float(reach.max()))
            i, j, dist = np.repeat(np.arange(len(cells)), k), neighbour.ravel(), dist.ravel()
            found = (j < len(cells)) & (dist <= reach[i])
            i, j = i[found], j[found]
            other_cluster = cluster[i] != cluster[j]
            _, merged = connected_components(csr_matrix((np.ones(int(other_cluster.sum())), (cluster[i][other_cluster], cluster[j][other_cluster])),
                                                        shape=(n_cluster, n_cluster)), directed=False)
            cluster = merged[cluster]
            n_cluster = int(cluster.max()) + 1

        # 3. noise out, objects numbered
        big = np.bincount(cluster, minlength=n_cluster) >= c.min_cells
        if not big.any():
            return ids.reshape(rows, cols)
        number = np.cumsum(big) - 1
        keep = big[cluster]
        ids[cells[keep]] = number[cluster[keep]]

        label, pts = number[cluster[keep]], points[keep]
        order = np.argsort(label, kind="stable")
        label, pts = label[order], pts[order]
        starts = np.flatnonzero(np.concatenate([[True], label[1:] != label[:-1]]))
        count = np.diff(np.concatenate([starts, [len(label)]]))
        self.summary = np.column_stack([label[starts], count, np.add.reduceat(pts, starts, axis=0) / count[:, None],
                                        np.minimum.reduceat(pts, starts, axis=0), np.maximum.reduceat(pts, starts, axis=0),
                                        np.minimum.reduceat(np.hypot(pts[:, 0], pts[:, 1]), starts)])
        return ids.reshape(rows, cols)