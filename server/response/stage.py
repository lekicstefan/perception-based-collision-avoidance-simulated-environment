from pathlib import Path

from server.pipeline.frame import Frame
from server.recording.debug_config import DebugConfig
from server.response.config import ResponseConfig
from server.response.pool import Detection, MessagePool
from server.response.recorder import ResponseRecorder


class ResponseStage:
    name = "response"

    def __init__(self, config: ResponseConfig, debug: DebugConfig):
        self.config = config
        self.pool = MessagePool(config)
        self.recorder = ResponseRecorder(debug)

    def process(self, frame: Frame) -> None:
        """Turns the collisions into messages: the stop position of every active message goes to the message stage, and so do the removals."""
        tracks = {t.id: t for t in frame.tracks}
        odometer = frame.bundle.odometer
        detections = {c.area.id: Detection(odometer + c.distance_m - self.config.clearance_m, c.enter_s, tracks[c.area.id].speed < self.config.static_object_mps)
                      for c in frame.collisions}
        frame.risks, frame.removed = self.pool.update(frame.bundle.frame_id, frame.header.speed, detections)
        self.recorder.add(frame.header.t, self.pool.entries, frame.header.speed, odometer)

    def save(self, run_dir: Path) -> None:
        self.recorder.save(run_dir)