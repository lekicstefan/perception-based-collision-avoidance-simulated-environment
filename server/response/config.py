from dataclasses import dataclass


@dataclass(frozen=True)
class ResponseConfig:
    clearance_m: float          # the car should stand still this far before the point where it would touch the object
    frames_per_contact_s: float # a message becomes active when its object is on a collision course in this many frames in a row for every second until the contact
    min_frames: int             # ... but never in fewer frames than this
    ignore_new_within_s: float  # a collision this close in time (or closer) cannot create a message, it can only update one
    inactive_frames: int        # an active message becomes inactive when this many frames in a row show no collision
    remove_frames: int          # a message is dropped from the pool when this many frames in a row show no collision
    static_min_speed_mps: float # a message for an object that does not move can only become active while the car goes at least this fast
    static_object_mps: float    # an object slower than this does not move