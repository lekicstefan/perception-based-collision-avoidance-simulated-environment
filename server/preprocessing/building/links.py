import numpy as np

from server.preprocessing.building.lines import Lines


def mutual_links(lines: Lines, columns: int, gap_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidate links between a line and the lines of the next column. Each line keeps its closest link forward and
    backward, and a link counts if it is the closest one for both of its lines. Returns the lines a and b of every link and its gap."""
    n = lines.count
    per_col = np.bincount(lines.col, minlength=columns + 1)
    first_in_col = np.cumsum(per_col) - per_col
    next_n = per_col[lines.col + 1]
    a = np.repeat(np.arange(n), next_n)
    b = first_in_col[lines.col[a] + 1] + np.arange(len(a)) - np.repeat(np.cumsum(next_n) - next_n, next_n)
    gap = np.hypot(lines.x[a] - lines.x[b], lines.y[a] - lines.y[b])
    ok = (np.minimum(lines.high[a], lines.high[b]) > np.maximum(lines.low[a], lines.low[b])) & (gap <= gap_m)
    a, b, gap = a[ok], b[ok], gap[ok]
    closest = np.argsort(gap, kind="stable")
    best_next = np.zeros(len(a), dtype=bool)
    best_next[closest[np.unique(a[closest], return_index=True)[1]]] = True
    best_prev = np.zeros(len(a), dtype=bool)
    best_prev[closest[np.unique(b[closest], return_index=True)[1]]] = True
    mutual = best_next & best_prev
    return a[mutual], b[mutual], gap[mutual]