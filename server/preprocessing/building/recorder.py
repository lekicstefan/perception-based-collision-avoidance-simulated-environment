from pathlib import Path

import numpy as np


class BuildingRecorder:
    """Keeps the lines and surfaces of every scan for reports/ground_report.py."""

    def __init__(self):
        self.t, self.links, self.surfaces = [], [], []

    def add(self, t: float, links: np.ndarray, surfaces: np.ndarray) -> None:
        self.t.append(t)
        self.links.append(links)
        self.surfaces.append(surfaces)

    def save(self, run_dir: Path) -> None:
        if self.t:
            np.savez_compressed(run_dir / "building_surfaces.npz", t=np.array(self.t),
                                link_counts=np.array([len(k) for k in self.links]), links=np.concatenate(self.links),
                                surface_counts=np.array([len(k) for k in self.surfaces]), surfaces=np.concatenate(self.surfaces))