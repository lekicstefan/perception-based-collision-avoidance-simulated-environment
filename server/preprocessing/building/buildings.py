from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from server.preprocessing.building.config import BuildingConfig
from server.preprocessing.building.lines import Lines
from server.preprocessing.building.surfaces import Surfaces


@dataclass(frozen=True)
class Buildings:
    mean_x: np.ndarray       # per surface: centre
    mean_y: np.ndarray
    corner: np.ndarray       # per corner link of the surfaces: it joins two surfaces that are part of the same building
    group_of: np.ndarray     # per surface: its group, surfaces joined by corners or as parts of one wall are one group
    group_count: int
    is_building: np.ndarray  # per surface: its group has a surface of at least min_area_m2


class Shapes(NamedTuple):
    n_lines: np.ndarray      # per surface
    mean_x: np.ndarray       # centre
    mean_y: np.ndarray
    theta: np.ndarray        # direction (rad)


def find_buildings(lines: Lines, surfaces: Surfaces, config: BuildingConfig) -> Buildings:
    """A surface of at least min_area_m2 is a building, and so is every surface joined to it by a corner or as another part of the same wall."""
    shapes = _surface_shapes(lines, surfaces)
    sa, sb = surfaces.surface[surfaces.corner_a], surfaces.surface[surfaces.corner_b]
    corner = _perpendicular_corners(sa, sb, shapes, config)
    walls = _walls(lines, surfaces, shapes, config)
    bridge_a, bridge_b = _parts_of_one_wall(walls, config)
    touch_a, touch_b = _touching_corners(walls, config)
    joined_a, joined_b = np.concatenate([sa[corner], bridge_a, touch_a]), np.concatenate([sb[corner], bridge_b, touch_b])
    links = csr_matrix((np.ones(len(joined_a)), (joined_a, joined_b)), shape=(surfaces.count, surfaces.count))
    group_count, group_of = connected_components(links, directed=False)
    accepted = surfaces.area >= config.min_area_m2
    has_area = np.bincount(group_of, weights=accepted.astype(float), minlength=group_count) > 0
    return Buildings(shapes.mean_x, shapes.mean_y, corner, group_of, group_count, has_area[group_of])


def building_cells(lines: Lines, surfaces: Surfaces, buildings: Buildings) -> tuple[np.ndarray, np.ndarray]:
    """For every cell: its surface (-1 if its line was dropped) and whether it is part of a building."""
    used = lines.line_of >= 0
    cell_surface = np.full(len(lines.col_of), -1)
    cell_surface[used] = surfaces.surface[lines.line_of[used]]
    in_building = np.zeros(len(lines.col_of), dtype=bool)
    in_building[used] = buildings.is_building[cell_surface[used]]
    return cell_surface, in_building


def _surface_shapes(lines: Lines, surfaces: Surfaces) -> Shapes:
    """Number of lines, centre and direction of every surface."""
    surface, n_surface, lx, ly = surfaces.surface, surfaces.count, lines.x, lines.y
    n_lines = np.bincount(surface, minlength=n_surface)
    mean_x, mean_y = np.bincount(surface, weights=lx, minlength=n_surface) / n_lines, np.bincount(surface, weights=ly, minlength=n_surface) / n_lines
    cov_xx = np.bincount(surface, weights=lx * lx, minlength=n_surface) / n_lines - mean_x * mean_x
    cov_yy = np.bincount(surface, weights=ly * ly, minlength=n_surface) / n_lines - mean_y * mean_y
    cov_xy = np.bincount(surface, weights=lx * ly, minlength=n_surface) / n_lines - mean_x * mean_y
    return Shapes(n_lines, mean_x, mean_y, 0.5 * np.arctan2(2.0 * cov_xy, cov_xx - cov_yy))


def _perpendicular_corners(sa, sb, shapes: Shapes, config: BuildingConfig) -> np.ndarray:
    """Which links between two surfaces are corners: both surfaces have enough lines and meet at a right angle."""
    turn = np.abs((shapes.theta[sa] - shapes.theta[sb]) % np.pi - np.pi / 2)
    enough = (shapes.n_lines[sa] >= config.corner_min_lines) & (shapes.n_lines[sb] >= config.corner_min_lines)
    return enough & (turn <= np.radians(config.corner_angle_tol_deg))


class Walls(NamedTuple):
    """The surfaces that have enough lines to have a direction, as straight segments."""
    surface: np.ndarray      # the surface of every wall
    cx: np.ndarray           # centre
    cy: np.ndarray
    dx: np.ndarray           # direction, a unit vector
    dy: np.ndarray
    low: np.ndarray          # where the wall starts and ends along its direction, from its centre
    high: np.ndarray

    @property
    def ends(self) -> list:
        return [(self.cx + self.dx * e, self.cy + self.dy * e) for e in (self.low, self.high)]


def _walls(lines: Lines, surfaces: Surfaces, shapes: Shapes, config: BuildingConfig) -> Walls:
    surface = np.flatnonzero(surfaces.linked & (shapes.n_lines >= config.corner_min_lines))
    low, high = _extent_along(lines, surfaces, shapes)
    theta = shapes.theta[surface]
    return Walls(surface, shapes.mean_x[surface], shapes.mean_y[surface], np.cos(theta), np.sin(theta), low[surface], high[surface])


def _parts_of_one_wall(walls: Walls, config: BuildingConfig) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of surfaces that are parts of one straight wall cut apart by something in front of it: parallel, on the
    same line, and at most bridge_gap_m apart along it. Surfaces need enough lines, like for a corner."""
    w = walls
    # every wall (rows) against the ends of every other wall (columns), in the frame of the wall of the row
    (along0, across0), (along1, across1) = [_along_across(_cols(ex), _cols(ey), _rows(w.cx), _rows(w.cy), _rows(w.dx), _rows(w.dy)) for ex, ey in w.ends]
    parallel = np.abs(_rows(w.dx) * _cols(w.dx) + _rows(w.dy) * _cols(w.dy)) >= np.cos(np.radians(config.corner_angle_tol_deg))
    on_line = (across0 <= config.flat_tol_m) & (across1 <= config.flat_tol_m)
    gap = np.maximum.reduce([np.minimum(along0, along1) - _rows(w.high), _rows(w.low) - np.maximum(along0, along1), np.zeros_like(along0)])
    return _pairs(parallel & on_line & (gap <= config.bridge_gap_m), w.surface)


def _touching_corners(walls: Walls, config: BuildingConfig) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of perpendicular surfaces whose ends are at most link_gap_m apart. That is a corner even when the column
    where the two walls meet has no line, for example when the side wall is only seen above a lower roof."""
    w = walls
    perpendicular = np.abs(_rows(w.dx) * _cols(w.dx) + _rows(w.dy) * _cols(w.dy)) <= np.sin(np.radians(config.corner_angle_tol_deg))
    nearest = np.minimum.reduce([np.hypot(_rows(ax) - _cols(bx), _rows(ay) - _cols(by)) for ax, ay in w.ends for bx, by in w.ends])
    return _pairs(perpendicular & (nearest <= config.link_gap_m), w.surface)


def _pairs(mask: np.ndarray, surface: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The surfaces of every True in a square wall-against-wall table, without a wall against itself."""
    np.fill_diagonal(mask, False)
    i, j = np.nonzero(mask)
    return surface[i], surface[j]


def _rows(a: np.ndarray) -> np.ndarray:
    return a[:, None]


def _cols(a: np.ndarray) -> np.ndarray:
    return a[None, :]


def _extent_along(lines: Lines, surfaces: Surfaces, shapes: Shapes) -> tuple[np.ndarray, np.ndarray]:
    """First and last position of the lines of every surface along its own direction, from its centre."""
    s = surfaces.surface
    along = (lines.x - shapes.mean_x[s]) * np.cos(shapes.theta[s]) + (lines.y - shapes.mean_y[s]) * np.sin(shapes.theta[s])
    low, high = np.full(surfaces.count, np.inf), np.full(surfaces.count, -np.inf)
    np.minimum.at(low, s, along)
    np.maximum.at(high, s, along)
    return low, high


def _along_across(px, py, cx, cy, dx, dy):
    """Position of points along, and distance from, the line through (cx, cy) with the direction (dx, dy)."""
    rx, ry = px - cx, py - cy
    return rx * dx + ry * dy, np.abs(rx * dy - ry * dx)