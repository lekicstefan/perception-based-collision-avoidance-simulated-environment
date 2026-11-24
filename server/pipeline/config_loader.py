import json
import re
from dataclasses import fields
from pathlib import Path

from server.clustering.config import ClusteringConfig
from server.collision.config import CollisionConfig
from server.input.config import InputConfig
from server.output.config import MessageConfig
from server.pipeline.config import ProcessorConfig
from server.prediction.config import PredictionConfig
from server.preprocessing.building.config import BuildingConfig
from server.preprocessing.ground.config import GroundConfig
from server.recording.debug_config import DebugConfig
from server.response.config import ResponseConfig
from server.signs.config import SignsConfig
from server.tracking.config import TrackingConfig

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "processor"


def load_config(name: str) -> ProcessorConfig:
    path = CONFIG_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Available: {sorted(p.stem for p in CONFIG_DIR.glob('*.json'))}")
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("schema") != 1 or d.get("name") != name:
        raise ValueError(f"{path}: schema must be 1 and name must be '{name}'")
    return ProcessorConfig(name, _build(InputConfig, d["input"], "input"), _build(GroundConfig, d["ground"], "ground"),
                            _build(BuildingConfig, d["building"], "building"),
                            _build(ClusteringConfig, d["clustering"], "clustering"), _build(TrackingConfig, d["tracking"], "tracking"),
                            _build(PredictionConfig, d["prediction"], "prediction"),
                            _build(CollisionConfig, d["collision"], "collision"),
                            _build(ResponseConfig, d["response"], "response"),
                            _build(MessageConfig, d["messages"], "messages"),
                            _build(DebugConfig, d["debug"], "debug"),
                            _build(SignsConfig, d["signs"], "signs"))


def _build(cls, d: dict, label: str):
    """JSON keys are camelCase, the dataclass fields snake_case. Unknown and missing keys are errors."""
    names = {f.name for f in fields(cls)}
    given = {_snake(k): v for k, v in d.items()}
    unknown = sorted(set(given) - names)
    missing = sorted(names - set(given))
    if unknown or missing:
        raise ValueError(f"processor config '{label}': unknown keys {unknown}, missing keys {missing}")
    return cls(**given)


def _snake(key: str) -> str:
    return re.sub(r"([A-Z])", lambda m: "_" + m.group(1).lower(), key)