from __future__ import annotations

import numpy as np

from server.clustering.bridges import occluded_pairs
from server.clustering.clusters import Cluster, finish, measure
from server.clustering.components import label_components, linked_pairs
from server.clustering.config import ClusteringConfig
from server.clustering.links import neighbour_links
from server.clustering.merge import join_overlapping
from server.clustering.straight import straight_pairs
from server.input.lidar_geometry import LidarGeometry
from server.input.range_image import RangeImage


class Clusterer:
    def __init__(self, geometry: LidarGeometry, config: ClusteringConfig):
        self.geometry = geometry
        self.config = config
        self.index = np.arange(geometry.rows * geometry.cols).reshape(geometry.rows, geometry.cols)
        dirs = geometry.dirs_vehicle
        self.alpha_by_step = {k: np.arccos(np.clip(np.einsum("rcd,rcd->rc", dirs[:, :-k], dirs[:, k:]), -1.0, 1.0))
                              for k in range(2, config.bridge_columns + 1)}          # angle between the rays of cells k columns apart

    def cluster(self, img: RangeImage, other: np.ndarray) -> tuple[np.ndarray, list[Cluster]]:
        """Groups the cells in `other` into clusters. Returns the cluster number of every cell (-1 for none) and one card per cluster.
        Cells that are not in `other` are barriers: nothing is linked across them, except across a nearer object in the same row."""
        c, g = self.config, self.geometry
        ranges = img.range_m.astype(np.float64)
        points = g.points_vehicle(img)
        straight = straight_pairs(points[..., :2], other, c.collinear_tol_m)
        link_h = neighbour_links(ranges[:, :-1], ranges[:, 1:], other[:, :-1] & other[:, 1:], g.alpha_h, g.alpha_h, straight, c)
        link_v = neighbour_links(ranges[:-1], ranges[1:], other[:-1] & other[1:], g.alpha_v, g.alpha_v, np.zeros(g.alpha_v.shape, dtype=bool), c)
        pairs = [linked_pairs(self.index, link_h, 1), linked_pairs(self.index, link_v, 0),
                 occluded_pairs(ranges, img.valid, other, self.index, self.alpha_by_step, c)]
        labels = label_components(other, np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs]))
        if not (labels >= 0).any():
            return labels, []
        group, objects = join_overlapping(measure(labels, points, ranges), c.merge_margin_m)
        return finish(labels, group, objects, c.min_extent_m)