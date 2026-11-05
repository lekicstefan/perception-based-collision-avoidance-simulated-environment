from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from server.preprocessing.building.config import BuildingConfig
from server.preprocessing.building.lines import Lines
from server.preprocessing.building.links import mutual_links


@dataclass(frozen=True)
class Surfaces:
    """Chains of linked vertical lines, cut into flat surfaces."""
    surface: np.ndarray      # per line: its surface
    count: int
    link_a: np.ndarray       # links inside a surface: line a and line b
    link_b: np.ndarray
    corner_a: np.ndarray     # links between two surfaces, which are corners: line a and line b
    corner_b: np.ndarray
    area: np.ndarray         # per surface: area of its links
    linked: np.ndarray       # per surface: has at least one link inside it


def find_surfaces(lines: Lines, columns: int, config: BuildingConfig) -> Surfaces:
    a, b, gap = mutual_links(lines, columns, config.link_gap_m)
    surface, count = _split_chains(lines, a, b, config.flat_tol_m)
    inside = surface[a] == surface[b]                        # a link between two surfaces is a corner: not part of either
    corner_a, corner_b = a[~inside], b[~inside]
    a, b, gap = a[inside], b[inside], gap[inside]
    height = lines.high - lines.low
    area = np.bincount(surface[a], weights=gap * 0.5 * (height[a] + height[b]), minlength=count)
    linked = np.bincount(surface[a], minlength=count) > 0
    return Surfaces(surface, count, a, b, corner_a, corner_b, area, linked)


def _split_chains(lines: Lines, a, b, flat_tol_m: float) -> tuple[np.ndarray, int]:
    """Follows every chain of linked lines and starts a new surface where a line is off the straight line through
    the lines of the surface so far. Returns the surface of every line and the number of surfaces."""
    n = lines.count
    successor = np.full(n, -1)
    successor[a] = b
    has_previous = np.zeros(n, dtype=bool)
    has_previous[b] = True
    xs, ys, following = lines.x.tolist(), lines.y.tolist(), successor.tolist()
    surface = np.full(n, -1)
    n_surface = 0
    for head in np.flatnonzero(~has_previous).tolist():
        i, m = head, 0
        sx = sy = sxx = sxy = syy = 0.0                       # sums over the lines of the surface so far
        while i >= 0:
            px, py = xs[i], ys[i]
            if m >= 3 and _off_the_line(m, sx, sy, sxx, sxy, syy, px, py, flat_tol_m):
                n_surface += 1
                m = 0
                sx = sy = sxx = sxy = syy = 0.0
            surface[i] = n_surface
            m += 1
            sx, sy, sxx, sxy, syy = sx + px, sy + py, sxx + px * px, sxy + px * py, syy + py * py
            i = following[i]
        n_surface += 1
    return surface, n_surface


def _off_the_line(m, sx, sy, sxx, sxy, syy, px, py, tol_m: float) -> bool:
    """Is the point further than tol_m from the straight line through the m points summed up so far?"""
    mx, my = sx / m, sy / m
    angle = 0.5 * math.atan2(2.0 * (sxy / m - mx * my), (sxx / m - mx * mx) - (syy / m - my * my))
    return abs(-math.sin(angle) * (px - mx) + math.cos(angle) * (py - my)) > tol_m