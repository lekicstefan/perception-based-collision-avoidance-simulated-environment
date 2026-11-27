from __future__ import annotations

import math
from dataclasses import dataclass

from server.response.config import ResponseConfig


@dataclass(frozen=True)
class Detection:
    """One object on a collision course in this frame."""
    stop: float       # the odometer reading (m) the car should stand still before
    enter_s: float    # seconds until the contact
    static: bool      # the object does not move


@dataclass
class Entry:
    """A message in the pool. It is active once its object has been on a collision course for long enough."""
    stop: float
    count: int          # frames in a row with a collision, up to the last frame with one
    last_frame: int     # the last frame with a collision
    active: bool


class MessagePool:
    """One message for every object that was on a collision course lately. The messages that are active go to the car."""

    def __init__(self, config: ResponseConfig):
        self.config = config
        self.entries: dict[int, Entry] = {}

    def update(self, frame_id: int, speed: float, detections: dict[int, Detection]) -> tuple[dict[int, float], set[int]]:
        """Returns the stop position of every active message that was seen in this frame, and the ids of the messages that became inactive."""
        c = self.config
        offers: dict[int, float] = {}
        for oid, d in detections.items():
            old = self.entries.get(oid)
            if old is None and d.enter_s <= c.ignore_new_within_s:
                continue
            count = old.count + 1 if old is not None and old.last_frame == frame_id - 1 else 1
            active = old is not None and old.active
            needed = max(c.min_frames, math.ceil(d.enter_s * c.frames_per_contact_s))
            if not active and count >= needed and not (d.static and speed < c.static_min_speed_mps):
                active = True
            self.entries[oid] = Entry(d.stop, count, frame_id, active)
            if active:
                offers[oid] = d.stop
        inactive: set[int] = set()
        for oid, e in list(self.entries.items()):
            gap = frame_id - e.last_frame
            if oid in detections or gap == 0:
                continue
            if e.active and gap >= c.inactive_frames:
                e.active = False
                inactive.add(oid)
            if gap >= c.remove_frames:
                del self.entries[oid]
        return offers, inactive