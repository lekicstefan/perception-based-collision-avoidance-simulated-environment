import numpy as np


def straight_pairs(xy: np.ndarray, used: np.ndarray, tol_m: float) -> np.ndarray:
    """For every pair of cells next to each other in a row: do they lie, together with the cell before or after them, on a straight
    line seen from above (within tol_m)? A surface seen almost edge-on does, a jump in distance does not.
    xy is the position of every cell seen from above and `used` says which cells count. The result has one column less than xy."""
    xy = np.where(used[..., None], xy, 0.0)
    p0, p1, p2 = xy[:, :-2], xy[:, 1:-1], xy[:, 2:]
    chord, offset = p2 - p0, p1 - p0
    off_line = np.abs(chord[..., 0] * offset[..., 1] - chord[..., 1] * offset[..., 0]) / np.maximum(np.hypot(chord[..., 0], chord[..., 1]), 1e-9)
    middle_on_line = used[:, :-2] & used[:, 1:-1] & used[:, 2:] & (off_line <= tol_m)
    pairs = np.zeros((xy.shape[0], xy.shape[1] - 1), dtype=bool)
    pairs[:, :-1] |= middle_on_line
    pairs[:, 1:] |= middle_on_line
    return pairs