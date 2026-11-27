import numpy as np
import torch
from torch.utils.data import Dataset

from server.signs.training.compose import Composer


class SignSamples(Dataset):
    """length pictures with their classes. With fixed they are the same every time (validation), otherwise new ones every time."""

    def __init__(self, composer: Composer, length: int, seed: int, fixed: bool):
        self.composer, self.length, self.seed, self.fixed = composer, length, seed, fixed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        rng = np.random.default_rng([self.seed, i]) if self.fixed else np.random.default_rng()
        label = self.composer.draw_label(rng)
        image = torch.from_numpy(self.composer.make(rng, label).copy()).permute(2, 0, 1).float() / 255.0
        return image, label