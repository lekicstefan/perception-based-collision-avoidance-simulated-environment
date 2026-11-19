from __future__ import annotations

from typing import NamedTuple

import numpy as np

from server.tracking.config import TrackingConfig


class Edges(NamedTuple):
    """The two outermost columns of every cluster. Positions are seen from above, in the vehicle frame."""
    left: np.ndarray         # (clusters, 2): where its leftmost column is
    right: np.ndarray
    left_real: np.ndarray    # the cells beside that column see past the object, so it really ends there
    right_real: np.ndarray
    first_col: np.ndarray    # the column of the left edge
    last_col: np.ndarray


def find_edges(labels: np.ndarray, ranges: np.ndarray, xy: np.ndarray, config: TrackingConfig) -> Edges:
    """Which edges of every cluster are real. An edge is cut, not real, where the next column holds a return that is not
    farther: something nearer hides what is beyond, or the view ends. At least one cluster is needed."""
    count = int(labels.max()) + 1
    rows, cols = np.nonzero(labels >= 0)
    lab = labels[rows, cols]
    first_col = np.full(count, labels.shape[1])
    last_col = np.full(count, -1)
    np.minimum.at(first_col, lab, cols)
    np.maximum.at(last_col, lab, cols)
    left, left_real = _edge(rows, cols, lab, first_col, -1, ranges, xy, count, config)
    right, right_real = _edge(rows, cols, lab, last_col, 1, ranges, xy, count, config)
    return Edges(left, right, left_real, right_real, first_col, last_col)


def _edge(rows, cols, lab, edge_col, side, ranges, xy, count, config):
    """Position and reality of one side of every cluster; side is -1 for the left edge and 1 for the right one."""
    on_edge = cols == edge_col[lab]
    r, c, l = rows[on_edge], cols[on_edge], lab[on_edge]
    beside = c + side
    inside = (beside >= 0) & (beside < ranges.shape[1])
    neighbour = np.where(inside, ranges[r, np.clip(beside, 0, ranges.shape[1] - 1)], np.nan)
    sees_past = inside & (np.isnan(neighbour) | (neighbour > ranges[r, c] + config.edge_see_through_m))
    n = np.maximum(np.bincount(l, minlength=count), 1)
    real = np.bincount(l, weights=sees_past.astype(float), minlength=count) >= config.edge_real_fraction * n
    position = np.stack([np.bincount(l, weights=xy[r, c, 0], minlength=count),
                         np.bincount(l, weights=xy[r, c, 1], minlength=count)], axis=1) / n[:, None]
    return position, real