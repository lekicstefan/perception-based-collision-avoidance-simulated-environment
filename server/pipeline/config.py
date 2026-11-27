from dataclasses import dataclass

from server.clustering.config import ClusteringConfig
from server.collision.config import CollisionConfig
from server.input.config import InputConfig
from server.output.config import MessageConfig
from server.prediction.config import PredictionConfig
from server.preprocessing.building.config import BuildingConfig
from server.preprocessing.ground.config import GroundConfig
from server.recording.debug_config import DebugConfig
from server.response.config import ResponseConfig
from server.signs.config import SignsConfig
from server.tracking.config import TrackingConfig


@dataclass(frozen=True)
class ProcessorConfig:
    name: str
    input: InputConfig
    ground: GroundConfig
    building: BuildingConfig
    clustering: ClusteringConfig
    tracking: TrackingConfig
    prediction: PredictionConfig
    collision: CollisionConfig
    response: ResponseConfig
    messages: MessageConfig
    debug: DebugConfig
    signs: SignsConfig