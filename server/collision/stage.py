from pathlib import Path

from server.collision.collision import Collision
from server.collision.config import CollisionConfig
from server.collision.contact import contact_window
from server.collision.recorder import CollisionRecorder
from server.pipeline.frame import Frame
from server.recording.debug_config import DebugConfig


class CollisionStage:
    name = "collision"

    def __init__(self, config: CollisionConfig, debug: DebugConfig):
        self.config = config
        self.middle_m = 0.5 * (config.car_front_m - config.car_rear_m)    # the middle of the car, ahead of the rear axle
        self.recorder = CollisionRecorder(config, debug)

    def process(self, frame: Frame) -> None:
        """Every object whose path meets the car's path, with the time of the first contact. The car keeps its speed and direction.
        An object that is entirely behind the middle of the car at the start is left out: braking cannot keep the car from touching it."""
        speed = frame.header.speed
        frame.collisions = []
        for area in frame.risk_areas:
            if area.plain_now[2] < self.middle_m:
                continue
            window = contact_window(area, speed, self.config)
            if window is not None:
                frame.collisions.append(Collision(area, window[0], window[1], speed * window[0]))
        self.recorder.add(frame.header.t, frame.collisions)

    def save(self, run_dir: Path) -> None:
        self.recorder.save(run_dir)