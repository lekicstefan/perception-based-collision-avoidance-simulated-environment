from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Verdict(NamedTuple):
    """How the points of the current row relate to the ground seen so far in their columns."""
    delta: np.ndarray        # horizontal gap to the last ground point
    error: np.ndarray        # height above the predicted ground
    tolerance: np.ndarray    # how far off the prediction still counts as ground
    ahead: np.ndarray        # not nearer than the last ground point (within behind_tol_m)
    near: np.ndarray         # close to the last ground point, on a gentle slope

    @property
    def fits(self) -> np.ndarray:
        return self.ahead & ((np.abs(self.error) <= self.tolerance) | self.near)


class ColumnState:
    """What is known of the ground in every column, from the lowest beam up to the current row."""

    def __init__(self, columns: int):
        self.dist = np.zeros(columns)                    # last ground point of the column: horizontal distance
        self.height = np.zeros(columns)                  # and height
        self.slope = np.zeros(columns)
        self.known = np.zeros(columns, dtype=bool)       # the column has a slope estimate
        self.stepped = np.zeros(columns, dtype=bool)     # the last accepted point was a curb step
        self.pending = np.zeros(columns, dtype=bool)     # that step is not confirmed yet
        self.pending_row = np.zeros(columns, dtype=int)
        self.saved = np.zeros((4, columns))              # state before the pending step: dist, height, slope, known

    def mark_pending(self, step: np.ndarray, row: int) -> None:
        self.saved[:, step] = np.stack([self.dist, self.height, self.slope, self.known.astype(float)])[:, step]
        self.pending_row[step] = row
        self.pending |= step

    def rewind(self, bad: np.ndarray) -> None:
        """Back to the state before the pending step."""
        self.dist[bad], self.height[bad], self.slope[bad], self.known[bad] = self.saved[0][bad], self.saved[1][bad], self.saved[2][bad], self.saved[3][bad] > 0
        self.stepped[bad] = False