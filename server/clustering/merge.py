import numpy as np
from scipy.sparse.csgraph import connected_components

from server.clustering.clusters import Stats


def join_overlapping(stats: Stats, margin_m: float) -> tuple[np.ndarray, Stats]:
    """Joins the clusters whose boxes touch or overlap, give or take margin_m, in all three directions.
    The pieces of one object overlap (a roof over a bonnet, a trunk under its crown), different objects mostly do not.
    Returns the new object of every cluster, and the numbers of the objects."""
    a_min, a_max = stats.box_min[:, None, :], stats.box_max[:, None, :]
    b_min, b_max = stats.box_min[None, :, :], stats.box_max[None, :, :]
    touching = np.all((a_min - margin_m <= b_max) & (b_min <= a_max + margin_m), axis=2)
    count, group = connected_components(touching, directed=False)

    box_min, box_max = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(box_min, group, stats.box_min)
    np.maximum.at(box_max, group, stats.box_max)
    order = np.lexsort((stats.nearest_range_m, group))
    nearest = order[np.flatnonzero(np.concatenate([[True], group[order][1:] != group[order][:-1]]))]
    cells = np.bincount(group, weights=stats.cells, minlength=count).astype(int)
    return group, Stats(cells, box_min, box_max, stats.nearest[nearest], stats.nearest_range_m[nearest])