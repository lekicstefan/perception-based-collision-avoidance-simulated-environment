from server.collision.config import CollisionConfig
from server.communication import protocol as P
from server.pipeline.frame import Frame
from server.signs.classes import STOP
from server.signs.config import SignsConfig


class SignResponse:
    """Turns the confirmed signs into the one sign message for the car.

    The message carries the place where the car's rear axle must be (odometer reading) when its front is `clearance_m` in front of
    the sign line, and the speed it must have there: the target of a speed limit, standstill for a stop sign. Python does all
    the geometry, the car only brakes towards it. The nearest sign whose line the car's front has not passed yet is sent in every
    frame; the car remembers by sign id which reactions it has already done."""
    name = "sign_response"

    def __init__(self, config: SignsConfig, collision: CollisionConfig):
        self.clearance = config.clearance_m
        self.hold = config.stop_hold_s
        self.front = collision.car_front_m

    def process(self, frame: Frame) -> None:
        ahead = [s for s in frame.signs if s.x > self.front]       # signs the memory still holds after the car passed them are left out
        if not ahead:
            return
        s = min(ahead, key=lambda c: c.x)
        position = frame.bundle.odometer + s.x - self.front - self.clearance
        if s.label == STOP:
            frame.sign_message = P.SignMessage(s.id, P.SignKind.STOP, position, 0.0, self.hold)
        else:
            frame.sign_message = P.SignMessage(s.id, P.SignKind.SPEED_LIMIT, position, s.target_kmh / 3.6, 0.0)