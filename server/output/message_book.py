from __future__ import annotations

from server.communication import protocol as P


class MessageBook:
    """The processor's list of active messages, one per object id. An update only moves a stop position closer."""

    def __init__(self, min_brake: float):
        self.min_brake = min_brake
        self.stops: dict[int, float] = {}

    def offer(self, object_id: int, stop: float, speed: float, odometer: float) -> None:
        """A risk seen in this frame. A new one becomes a message only when the braking it needs reaches min_brake."""
        if object_id in self.stops:
            self.stops[object_id] = min(self.stops[object_id], stop)
            return
        remaining = stop - odometer
        if remaining <= 0.0 or speed * speed / (2.0 * remaining) >= self.min_brake:
            self.stops[object_id] = stop

    def remove(self, object_id: int) -> None:
        self.stops.pop(object_id, None)

    def nearest(self) -> P.StopMessage | None:
        if not self.stops:
            return None
        oid = min(self.stops, key=self.stops.get)
        return P.StopMessage(oid, self.stops[oid])