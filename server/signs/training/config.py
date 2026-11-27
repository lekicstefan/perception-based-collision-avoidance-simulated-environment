import json
from dataclasses import dataclass
from pathlib import Path

from server.pipeline.config_loader import _build

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs" / "signs" / "train.json"


@dataclass(frozen=True)
class TrainConfig:
    texture_dir: str           # the pictures of the signs, in the sub folders named in classes.FOLDERS (20, 30, 40, children, stop)
    background_dir: str        # the crops of clusters that are not signs, from export_crops
    output_dir: str            # where the trained model goes
    input_px: int              # the model sees crops of this width and height (a multiple of 16)
    sign_cache_px: int         # the sign pictures are kept at this size and shrunk further when they are pasted
    min_sign_px: int           # a pasted sign is between this wide ...
    max_sign_px: int           # ... and this wide, in the pixels of the model input
    background_share: float    # this share of the training pictures holds no sign
    validation_share: float    # the last of the background crops (by time) are kept for validation, this share of them
    epochs: int
    samples_per_epoch: int     # new pictures are made for every epoch
    validation_samples: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    seed: int


def load_config(path: Path) -> TrainConfig:
    return _build(TrainConfig, json.loads(path.read_text(encoding="utf-8")), "signs training")