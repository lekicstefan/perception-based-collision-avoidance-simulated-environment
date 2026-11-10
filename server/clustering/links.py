from __future__ import annotations

import numpy as np

from server.clustering.config import ClusteringConfig


def neighbour_links(range_a: np.ndarray, range_b: np.ndarray, both_used: np.ndarray, alpha: np.ndarray, pitch: np.ndarray | float,
                    straight: np.ndarray, config: ClusteringConfig) -> np.ndarray:
    """Which pairs of cells belong together. alpha is the angle between their rays, pitch the angle that sets how far apart
    they may be (alpha for ordinary neighbours, 0 for cells further apart).
    The angle beta, at the farther cell, is large when the cells lie on one surface and small at a jump in distance. A surface
    seen almost edge-on gives a small beta too, so a smaller beta is accepted when `straight` says the cells lie on a straight
    line seen from above."""
    a = np.where(both_used, range_a, 1.0)
    b = np.where(both_used, range_b, 1.0)
    far, near = np.maximum(a, b), np.minimum(a, b)
    beta = np.arctan2(near * np.sin(alpha), far - near * np.cos(alpha))
    gap = np.sqrt(np.maximum(a * a + b * b - 2.0 * a * b * np.cos(alpha), 0.0))
    gap_cap = np.maximum(config.gap_cap_m, config.gap_pitch_factor * far * pitch)
    one_surface = (beta > np.radians(config.beta_deg)) | (straight & (beta > np.radians(config.weak_beta_deg)))
    return both_used & one_surface & (gap <= gap_cap)