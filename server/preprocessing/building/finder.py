from __future__ import annotations

import numpy as np

from server.input.lidar_geometry import LidarGeometry
from server.input.range_image import RangeImage
from server.preprocessing.building.attach import attach_fragments
from server.preprocessing.building.buildings import Buildings, building_cells, find_buildings
from server.preprocessing.building.config import BuildingConfig
from server.preprocessing.building.ground_check import groups_that_stay
from server.preprocessing.building.lines import Lines, find_lines
from server.preprocessing.building.surfaces import Surfaces, find_surfaces
from server.preprocessing.labels import BUILDING, OTHER


class BuildingFinder:
    def __init__(self, geometry: LidarGeometry, config: BuildingConfig):
        self.config = config
        dirs = geometry.dirs_vehicle
        self.dir_x, self.dir_y, self.dir_z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        self.origin = geometry.origin
        self.alpha_v = geometry.alpha_v
        self.links = np.zeros((0, 5))        # of the last scan, for the report
        self.surfaces = np.zeros((0, 4))

    def mark(self, img: RangeImage, labels: np.ndarray) -> np.ndarray:
        """Changes the label of the cells of buildings from OTHER to BUILDING, in place."""
        c = self.config
        self.links = np.zeros((0, 5))
        self.surfaces = np.zeros((0, 4))
        valid, x, y, z, d = self._points(img)
        lines = find_lines(valid & (labels == OTHER), d, x, y, z, c.line_tol_m, c.line_min_points)
        if lines is None:
            return labels
        surfaces = find_surfaces(lines, labels.shape[1], c)
        buildings = find_buildings(lines, surfaces, c)
        buildings = attach_fragments(lines, surfaces, buildings, c, img.range_m, z, self.alpha_v)
        cell_surface, in_building = building_cells(lines, surfaces, buildings)
        stays = groups_that_stay(labels, y, lines, cell_surface, in_building, buildings, c)
        self._relabel(labels, lines, cell_surface, in_building, buildings, stays)
        self._record(lines, surfaces, buildings, stays)
        return labels

    def _points(self, img: RangeImage):
        """Position of every cell in the vehicle frame and its horizontal distance from the sensor."""
        valid = img.valid
        r = np.where(valid, img.range_m, 0.0).astype(np.float64)
        x = self.origin[0] + r * self.dir_x
        y = self.origin[1] + r * self.dir_y
        z = self.origin[2] + r * self.dir_z
        d = r * np.hypot(self.dir_x, self.dir_y)
        return valid, x, y, z, d

    def _relabel(self, labels, lines: Lines, cell_surface, in_building, buildings: Buildings, stays) -> None:
        kept = np.flatnonzero(in_building)
        in_building[kept] = stays[buildings.group_of[cell_surface[kept]]]
        labels[lines.row_of[in_building], lines.col_of[in_building]] = BUILDING

    def _record(self, lines: Lines, surfaces: Surfaces, buildings: Buildings, stays) -> None:
        """Links and surfaces for the report. Status: 0 no building, 1 building, 2 building that lost its label to the ground check."""
        status = np.where(buildings.is_building, np.where(stays[buildings.group_of], 1, 2), 0)
        la = np.concatenate([surfaces.link_a, surfaces.corner_a[buildings.corner]])
        lb = np.concatenate([surfaces.link_b, surfaces.corner_b[buildings.corner]])
        self.links = np.column_stack([lines.x[la], lines.y[la], lines.x[lb], lines.y[lb], status[surfaces.surface[la]]]).astype(float)
        self.surfaces = np.column_stack([buildings.mean_x, buildings.mean_y, surfaces.area, status])[surfaces.linked].astype(float)