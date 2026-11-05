import numpy as np

from server.preprocessing.building.buildings import Buildings
from server.preprocessing.building.config import BuildingConfig
from server.preprocessing.building.lines import Lines
from server.preprocessing.labels import GROUND


def groups_that_stay(labels: np.ndarray, y: np.ndarray, lines: Lines, cell_surface, in_building, buildings: Buildings,
                     config: BuildingConfig) -> np.ndarray:
    """Per group of surfaces: False if it is a left or right building with ground beside it. Only when remove_by_ground is on."""
    stays = np.ones(buildings.group_count, dtype=bool)
    if not config.remove_by_ground:
        return stays
    ground = labels == GROUND
    cells = np.flatnonzero(in_building)
    cell_group = buildings.group_of[cell_surface[cells]]
    for g in np.unique(cell_group):
        if _has_ground_beside(cells[cell_group == g], ground, y, lines, config.side_offset_m):
            stays[g] = False
    return stays


def _has_ground_beside(mine, ground, y, lines: Lines, side_offset_m: float) -> bool:
    """Is there ground next to the lowest row of the group, on the outer side, with ground in the row below as well?"""
    centre = 0.5 * (lines.y_of[mine].min() + lines.y_of[mine].max())
    bottom = int(lines.row_of[mine].max())
    if abs(centre) < side_offset_m or bottom == 0:
        return False
    y_bottom = lines.y_of[mine[lines.row_of[mine] == bottom]]
    beyond = y[bottom] > y_bottom.max() if centre > 0 else y[bottom] < y_bottom.min()
    beside = np.flatnonzero(ground[bottom] & beyond)
    return ground[bottom - 1, beside].any()