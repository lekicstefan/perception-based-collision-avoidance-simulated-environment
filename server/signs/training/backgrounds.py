from pathlib import Path

import numpy as np
from PIL import Image


def load(directory: Path, px: int, validation_share: float) -> tuple[np.ndarray, np.ndarray]:
    """The crops of clusters that are not signs, at px x px. The last ones by file name, which is the last ones in time, are for validation."""
    paths = sorted(directory.glob("*.png"))
    if not paths:
        raise SystemExit(f"no crops in {directory}: run server.signs.training.export_crops first")
    images = np.stack([np.asarray(Image.open(p).convert("RGB").resize((px, px), Image.Resampling.BILINEAR)) for p in paths])
    cut = int(len(paths) * (1.0 - validation_share))
    return images[:cut], images[cut:]