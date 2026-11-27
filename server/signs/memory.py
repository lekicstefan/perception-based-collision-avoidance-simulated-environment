from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from server.signs.config import SignsConfig
from server.signs.readings import Group


@dataclass
class Entry:
    """A sign the stage remembers. It stands still, so it is kept in the world frame."""
    id: int
    position: np.ndarray
    candidate: int           # the class of the readings in a row ...
    streak: int              # ... and how many there are
    label: int | None = None     # the confirmed class, None until the sign is confirmed
    probability: float = 0.0
    seen: int = 0
    last_t: float = 0.0
    confirmed_t: float = 0.0


class SignMemory:
    """Remembers the signs across frames. A sign is confirmed when its readings give the same class, each with at least min_probability,
    in confirm_frames readings in a row. A reading that does not (a weak one, or none at all) ends the row."""

    def __init__(self, config: SignsConfig):
        self.config = config
        self.entries: dict[int, Entry] = {}
        self.next_id = 1

    def update(self, t: float, groups: list[Group]) -> set[int]:
        """Takes the signs found in one picture (capture time t). Returns the ids of the signs that were confirmed, or changed class, by it."""
        c = self.config
        pairs = sorted(((float(np.hypot(*(e.position - g.position))), e.id, i) for e in self.entries.values() for i, g in enumerate(groups)))
        entry_of: dict[int, int] = {}
        used = set()
        for distance, eid, i in pairs:
            if distance <= c.link_radius_m and eid not in used and i not in entry_of:
                used.add(eid)
                entry_of[i] = eid
        confirmed: set[int] = set()
        for e in self.entries.values():
            if e.id not in used:
                e.streak = 0
        for i, g in enumerate(groups):
            if i in entry_of:
                e = self.entries[entry_of[i]]
                e.position = g.position
            else:
                e = Entry(self.next_id, g.position, g.label, 0)
                self.entries[e.id] = e
                self.next_id += 1
            e.seen += 1
            e.last_t = t
            e.probability = g.probability
            if g.probability < c.min_probability:
                e.streak = 0
                continue
            e.candidate, e.streak = (g.label, e.streak + 1) if g.label == e.candidate else (g.label, 1)
            if e.streak >= c.confirm_frames and e.label != e.candidate:
                e.label, e.confirmed_t = e.candidate, t
                confirmed.add(e.id)
        for eid in [e.id for e in self.entries.values() if t - e.last_t > c.forget_s]:
            del self.entries[eid]
        return confirmed

    def confirmed(self) -> list[Entry]:
        return [e for e in self.entries.values() if e.label is not None]