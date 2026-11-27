import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def linked_pairs(index: np.ndarray, link: np.ndarray, axis: int, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """The flat numbers of the two cells of every link. link[r, c] links a cell to the one `step` cells further to the right
    (axis 1) or further down (axis 0)."""
    if axis == 1:
        return index[:, :-step][link], index[:, step:][link]
    return index[:-step][link], index[step:][link]


def label_components(used: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Groups of cells joined by links, given as the flat numbers of the two cells of every link. Gives every used cell
    the number of its group, from 0, and -1 to the others."""
    graph = csr_matrix((np.ones(len(first), dtype=np.int8), (first, second)), shape=(used.size, used.size))
    _, group_of_cell = connected_components(graph, directed=False)
    labels = np.full(used.shape, -1, dtype=np.int32)
    _, labels[used] = np.unique(group_of_cell[used.ravel()], return_inverse=True)
    return labels