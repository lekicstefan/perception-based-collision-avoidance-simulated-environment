from pathlib import Path

import numpy as np
from PIL import Image

from server.signs.classes import FOLDERS
from server.signs.training.compose import soft_square

SUFFIXES = {".png", ".jpg", ".jpeg"}


def load(directory: Path, px: int) -> tuple[np.ndarray, np.ndarray]:
    """Every picture in the sub folders named in classes.FOLDERS, as RGBA at px x px, and its class.
    A picture with transparent parts keeps them (a round or triangular plate); a fully opaque one gets a soft square edge."""
    images, labels = [], []
    for label, name in enumerate(FOLDERS):
        for path in sorted((directory / name).glob("*")) if (directory / name).is_dir() else []:
            if path.suffix.lower() not in SUFFIXES:
                continue
            with Image.open(path) as picture:
                rgba = np.asarray(picture.convert("RGBA").resize((px, px), Image.Resampling.BILINEAR)).copy()
            if rgba[..., 3].min() == 255:
                rgba[..., 3] = (soft_square(px) * 255.0).astype(np.uint8)
            images.append(rgba)
            labels.append(label)
    return (np.stack(images) if images else np.empty((0, px, px, 4), dtype=np.uint8)), np.array(labels, dtype=int)