from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Lines:
    """The vertical lines of one scan. Cells are listed column by column, nearest first."""
    col_of: np.ndarray       # per cell: column
    row_of: np.ndarray       # per cell: row
    y_of: np.ndarray         # per cell: y in the vehicle frame
    line_of: np.ndarray      # per cell: its line, -1 if the line has too few cells
    low: np.ndarray          # per line: lowest z
    high: np.ndarray         # per line: highest z
    x: np.ndarray            # per line: mean x
    y: np.ndarray            # per line: mean y
    col: np.ndarray          # per line: column

    @property
    def count(self) -> int:
        return len(self.col)


def find_lines(other: np.ndarray, d, x, y, z, tol_m: float, min_points: int) -> Lines | None:
    """In every column the cells are sorted by distance and cut into groups that are at most tol_m wide.
    A group of at least min_points cells is a line. None when there is no line."""
    key = np.where(other, d, np.inf)
    order = np.argsort(key, axis=0, kind="stable")
    d_sorted = np.take_along_axis(key, order, axis=0)
    group = _group_ids(d_sorted, tol_m)
    col_of, k_of = np.nonzero(np.isfinite(d_sorted).T)
    if len(col_of) == 0:
        return None
    row_of = order[k_of, col_of]
    group_of = group[k_of, col_of]
    first = np.concatenate([[True], (col_of[1:] != col_of[:-1]) | (group_of[1:] != group_of[:-1])])
    starts = np.flatnonzero(first)
    group_index = np.cumsum(first) - 1                                  # which group every cell is in
    count = np.diff(np.concatenate([starts, [len(col_of)]]))
    zc, xc, yc = z[row_of, col_of], x[row_of, col_of], y[row_of, col_of]
    keep = count >= min_points
    line_id = np.where(keep, np.cumsum(keep) - 1, -1)                   # per group
    if not keep.any():
        return None
    return Lines(col_of, row_of, yc, line_id[group_index],
                 np.minimum.reduceat(zc, starts)[keep], np.maximum.reduceat(zc, starts)[keep],
                 (np.add.reduceat(xc, starts) / count)[keep], (np.add.reduceat(yc, starts) / count)[keep], col_of[starts][keep])


def _group_ids(d_sorted: np.ndarray, tol_m: float) -> np.ndarray:
    """Number of the group of every sorted cell, counted per column, -1 for cells without a return."""
    rows, cols = d_sorted.shape
    group = np.full((rows, cols), -1)
    current = np.full(cols, -1)
    start = np.full(cols, -np.inf)
    for k in range(rows):
        has = np.isfinite(d_sorted[k])
        new = has & (d_sorted[k] - start > tol_m)
        current = current + new
        start = np.where(new, d_sorted[k], start)
        group[k] = np.where(has, current, -1)
    return group