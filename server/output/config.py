from dataclasses import dataclass


@dataclass(frozen=True)
class MessageConfig:
    min_brake: float      # m/s^2, a new risk becomes a message only when the braking it needs reaches this