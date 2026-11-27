import numpy as np

from server.clustering.config import ClusteringConfig
from server.clustering.links import neighbour_links


def occluded_pairs(ranges: np.ndarray, valid: np.ndarray, other: np.ndarray, index: np.ndarray, alpha_by_step: dict,
                   config: ClusteringConfig) -> tuple[np.ndarray, np.ndarray]:
    """Links between cells in one row that are k columns apart (k from 2 to bridge_columns), when every cell between them is a return
    nearer than both: something in front hides the gap, and the two may be two sides of one object, like a tree behind a pole.
    The pair then has to pass the same test as neighbours, with the gap limited to gap_cap_m.
    Returns the flat numbers of the two cells of every link."""
    nearest_return = np.where(valid, ranges, np.inf)          # cells that are not returns hide nothing
    between = nearest_return[:, 1:-1]                         # the farthest cell between c and c + k, for k = 2
    first, second = [np.empty(0, dtype=index.dtype)], [np.empty(0, dtype=index.dtype)]
    for k in range(2, config.bridge_columns + 1):
        a, b = ranges[:, :-k], ranges[:, k:]
        rows, cols = np.nonzero(other[:, :-k] & other[:, k:] & (between < np.minimum(a, b)))
        if len(rows):
            link = neighbour_links(a[rows, cols], b[rows, cols], np.ones(len(rows), dtype=bool), alpha_by_step[k][rows, cols], 0.0,
                                   np.zeros(len(rows), dtype=bool), config)
            first.append(index[rows, cols][link])
            second.append(index[rows, cols + k][link])
        between = np.maximum(between[:, :-1], nearest_return[:, k:-1])
    return np.concatenate(first), np.concatenate(second)