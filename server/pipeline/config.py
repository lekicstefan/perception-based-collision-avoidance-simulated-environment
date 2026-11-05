from dataclasses import dataclass

from server.output.config import MessageConfig
from server.preprocessing.building.config import BuildingConfig
from server.preprocessing.ground.config import GroundConfig
from server.recording.debug_config import DebugConfig


@dataclass(frozen=True)
class ProcessorConfig:
    name: str
    ground: GroundConfig
    building: BuildingConfig
    messages: MessageConfig
    debug: DebugConfig