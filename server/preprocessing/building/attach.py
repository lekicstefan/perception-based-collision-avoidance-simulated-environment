from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import maximum_filter

from server.preprocessing.building.buildings import Buildings, _along_across, _surface_shapes, _walls, building_cells
from server.preprocessing.building.config import BuildingConfig
from server.preprocessing.building.lines import Lines
from server.preprocessing.building.surfaces import Surfaces


def attach_fragments(lines: Lines, surfaces: Surfaces, buildings: Buildings, config: BuildingConfig,
                     ranges: np.ndarray, z: np.ndarray, alpha_v: np.ndarray) -> Buildings:
    """A surface that is not a building joins the buildings when it is a piece of one that something else hides. All three must hold:
    1. seen from above it lies on the extension of the wall of a building, at most bridge_gap_m beyond its end (or beside it), the
       allowed offset growing with that gap;
    2. in the range image it touches the cells of a building;
    3. it reaches as high as the building lines it touches, give or take one beam spacing (the top of a surface is only known to that).
    One pass: fragments join real buildings only, never other fragments. ranges is the range of every cell, z its height and
    alpha_v the angle between the rays of vertically neighbouring cells."""
    walls = _walls(lines, surfaces, _surface_shapes(lines, surfaces), config)
    anchors = np.flatnonzero(buildings.is_building[walls.surface])
    loose = np.flatnonzero(~buildings.is_building[surfaces.surface])
    if len(anchors) == 0 or len(loose) == 0:
        return buildings
    continues = np.zeros(surfaces.count, dtype=bool)
    continues[surfaces.surface[loose[_continues_a_wall(lines, walls, anchors, loose, config)]]] = True

    cell_surface, in_building = building_cells(lines, surfaces, buildings)
    rows, cols = lines.row_of, lines.col_of
    top = np.full(ranges.shape, -np.inf)
    top[rows[in_building], cols[in_building]] = lines.high[lines.line_of[in_building]]
    touched = maximum_filter(top, size=3)                    # per cell: the top of the highest building line among its 8 neighbours

    cells = np.flatnonzero((cell_surface >= 0) & ~in_building)
    r, c, s = rows[cells], cols[cells], cell_surface[cells]
    beam_m = ranges[r, c] * alpha_v[np.minimum(r, alpha_v.shape[0] - 1), c]
    reach = np.full(surfaces.count, -np.inf)                 # per surface: its highest cell, plus one beam spacing
    np.maximum.at(reach, s, z[r, c] + beam_m)
    touch = np.full(surfaces.count, -np.inf)                 # per surface: the highest building line it touches
    np.maximum.at(touch, s, touched[r, c])
    return replace(buildings, is_building=buildings.is_building | (continues & np.isfinite(touch) & (reach >= touch)))


def _continues_a_wall(lines: Lines, walls, anchors: np.ndarray, loose: np.ndarray, config: BuildingConfig) -> np.ndarray:
    """For every loose line: does it lie on the extension of a building wall, or beside it? The offset across the wall that still counts
    grows with the gap beyond the wall end, like the error of an extended line, and the gap is at most bridge_gap_m."""
    px, py = lines.x[loose][:, None], lines.y[loose][:, None]
    along, across = _along_across(px, py, walls.cx[anchors], walls.cy[anchors], walls.dx[anchors], walls.dy[anchors])
    gap = np.maximum.reduce([along - walls.high[anchors], walls.low[anchors] - along, np.zeros_like(along)])
    fits = (across <= config.flat_tol_m + np.tan(np.radians(config.corner_angle_tol_deg)) * gap) & (gap <= config.bridge_gap_m)
    return fits.any(axis=1)