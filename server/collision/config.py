from dataclasses import dataclass


@dataclass(frozen=True)
class CollisionConfig:
    car_front_m: float         # the collision box of the car reaches this far ahead of the rear axle (the origin of the car's frame) ...
    car_rear_m: float          # ... this far behind it ...
    car_half_width_m: float    # ... and this far to each side
    margin_m: float            # extra room around the car box on every side