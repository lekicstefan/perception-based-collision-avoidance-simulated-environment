from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from server.signs.classes import BACKGROUND
from server.signs.crop import resize
from server.signs.model import SignNet


class Classifier:
    """The trained sign network: the probability of every class for a list of crops (camera pixels, any size, square)."""

    def __init__(self, path: Path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.names: list[str] = saved["names"]
        self.input_px: int = saved["input_px"]
        self.model = SignNet(len(self.names))
        self.model.load_state_dict(saved["state"])
        self.model.eval()

    def probabilities(self, crops: list[np.ndarray]) -> np.ndarray:
        """Shape (number of crops, number of classes); the last class is "not a sign"."""
        if not crops:
            return np.empty((0, len(self.names)))
        batch = torch.from_numpy(np.stack([resize(c, self.input_px) for c in crops])).permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad():
            return torch.softmax(self.model(batch), dim=1).numpy()

    def readings(self, crops: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """The probabilities as in probabilities(), and for every crop where the network sees the sign it finds most likely: u, v from 0 to 1
        across the crop (left to right, top to bottom). The place is the brightest point of the heat map of that sign class."""
        if not crops:
            return np.empty((0, len(self.names))), np.empty((0, 2))
        batch = torch.from_numpy(np.stack([resize(c, self.input_px) for c in crops])).permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad():
            probabilities = torch.softmax(self.model(batch), dim=1)
            best = probabilities[:, :BACKGROUND].argmax(dim=1)
            maps = self.model.heatmap(batch)[torch.arange(len(crops)), best]                  # (n, h, w)
            maps = F.interpolate(maps[:, None], size=(self.input_px, self.input_px), mode="bilinear", align_corners=False)[:, 0]
            flat = maps.flatten(1).argmax(dim=1)
        places = torch.stack([(flat % self.input_px + 0.5) / self.input_px, (flat // self.input_px + 0.5) / self.input_px], dim=1)
        return probabilities.numpy(), places.numpy()