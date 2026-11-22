from pathlib import Path

from server.pipeline.frame import Frame
from server.prediction.config import PredictionConfig
from server.prediction.recorder import RiskRecorder
from server.prediction.sweep import risk_area
from server.recording.debug_config import DebugConfig


class PredictionStage:
    name = "prediction"

    def __init__(self, config: PredictionConfig, debug: DebugConfig):
        self.config = config
        self.recorder = RiskRecorder(debug)

    def process(self, frame: Frame) -> None:
        """Only confirmed tracks with a known speed that were measured in this frame go on: every one gets a risk area."""
        frame.risk_areas = [risk_area(t, frame.image.pose, self.config) for t in frame.tracks
                            if t.confirmed and t.misses == 0 and t.speed_sigma_mps <= self.config.max_speed_sigma_mps]
        self.recorder.add(frame.header.t, frame.risk_areas)

    def save(self, run_dir: Path) -> None:
        self.recorder.save(run_dir)