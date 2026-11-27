from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter

from server.signs.classes import BACKGROUND
from server.signs.training.config import TrainConfig

RESAMPLE = Image.Resampling.BILINEAR


class Composer:
    """Makes pictures like the crops of the clusters: the crop of something that is not a sign, with a sign pasted into it or not."""

    def __init__(self, signs: np.ndarray, labels: np.ndarray, backgrounds: np.ndarray, config: TrainConfig):
        self.signs, self.backgrounds, self.config = signs, backgrounds, config
        self.by_class = {int(c): np.flatnonzero(labels == c) for c in np.unique(labels)}
        self.classes = sorted(self.by_class)

    def draw_label(self, rng: np.random.Generator) -> int:
        """Not a sign for the share of the pictures set in the config, otherwise every class in the same share."""
        if rng.random() < self.config.background_share:
            return BACKGROUND
        return self.classes[int(rng.integers(len(self.classes)))]

    def make(self, rng: np.random.Generator, label: int) -> np.ndarray:
        image = _jitter(self.backgrounds[int(rng.integers(len(self.backgrounds)))], rng)
        if label != BACKGROUND:
            sign = self.signs[int(rng.choice(self.by_class[label]))]
            image = _paste(image, sign, int(rng.integers(self.config.min_sign_px, self.config.max_sign_px + 1)), rng)
        return _degrade(image, rng)


def _jitter(background: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random part of the crop, enlarged to the full size, sometimes mirrored."""
    px = background.shape[0]
    side = int(px * rng.uniform(0.7, 1.0))
    x, y = (int(v) for v in rng.integers(0, px - side + 1, 2))
    part = np.asarray(Image.fromarray(background[y:y + side, x:x + side]).resize((px, px), RESAMPLE))
    return part[:, ::-1] if rng.random() < 0.5 else part


def _paste(background: np.ndarray, sign: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """The sign turned a little, seen from a slight angle (narrower), with the few pixels of a far sign, a little lighter or darker,
    pasted at a random place. The alpha channel of the sign is its shape."""
    picture = Image.fromarray(sign).rotate(rng.uniform(-10.0, 10.0), resample=RESAMPLE)
    width = max(3, round(size * rng.uniform(0.65, 1.0)))
    low = max(4, round(size * rng.uniform(0.4, 1.0)))
    picture = picture.resize((max(3, round(low * width / size)), low), RESAMPLE).resize((width, size), RESAMPLE)
    pixels = np.asarray(picture, dtype=np.float32)
    colour = pixels[..., :3] * rng.uniform(0.7, 1.2) + rng.uniform(-15.0, 15.0)
    alpha = pixels[..., 3:] / 255.0
    x = int(rng.integers(0, background.shape[1] - width + 1))
    y = int(rng.integers(0, background.shape[0] - size + 1))
    out = background.astype(np.float32)
    out[y:y + size, x:x + width] = alpha * colour + (1.0 - alpha) * out[y:y + size, x:x + width]
    return out


@lru_cache(maxsize=None)
def soft_square(size: int) -> np.ndarray:
    """1 inside a square with round corners, fading to 0 at its border: no hard edge for the network to find."""
    axis = np.linspace(-1.0, 1.0, size)
    radius = (axis[None, :] ** 4 + axis[:, None] ** 4) ** 0.25
    return np.clip((1.0 - radius) / 0.2, 0.0, 1.0)


def _degrade(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Blur, brightness, contrast and noise, for every picture alike."""
    picture = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
    sigma = rng.uniform(0.0, 1.0)
    if sigma > 0.2:
        picture = picture.filter(ImageFilter.GaussianBlur(sigma))
    out = np.asarray(picture, dtype=np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-20.0, 20.0)
    out = out + rng.normal(0.0, rng.uniform(0.0, 6.0), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)