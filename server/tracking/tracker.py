from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from server.clustering.clusters import Cluster
from server.geometry.frames import rotate_to_world, vehicle_to_world, world_to_vehicle
from server.tracking.association import attach, match_in_rounds
from server.tracking.config import TrackingConfig
from server.tracking.edges import Edges
from server.tracking.kalman import predict, update
from server.tracking.measurement import Measurement, measure_group
from server.tracking.track import Track


@dataclass
class Tracked:
    """A track while it is being worked on."""
    id: int
    state: np.ndarray            # x, y, vx, vy in the world frame
    cov: np.ndarray
    extent: float                # how big the object has been seen, seen from above (m)
    width: float | None          # its width between two real edges, when it was seen
    box_min: np.ndarray          # the clusters of the latest match, in the vehicle frame of that frame
    box_max: np.ndarray
    nearest: np.ndarray
    kind: int
    hits: int = 1
    misses: int = 0
    age: int = 1
    static_frames: int = 0
    merge_votes: int = 0
    matched: bool = True         # matched in this frame; a new track counts as matched


class Tracker:
    """Keeps the tracks from frame to frame. Every frame goes the same way: extrapolate every track to the new time,
    match the clusters to the tracks, correct the tracks with what was matched, start tracks for the rest and end the
    ones that were lost."""

    def __init__(self, config: TrackingConfig):
        self.config = config
        self.tracks: list[Tracked] = []
        self.next_id = 1
        self.last_t: float | None = None

    def update(self, t: float, pose: tuple, clusters: list[Cluster], edges: Edges | None) -> tuple[list[Track], set[int]]:
        """Returns the tracks of this frame and the ids of the tracks that ended in it."""
        c = self.config
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        for tr in self.tracks:
            tr.state, tr.cov = predict(tr.state, tr.cov, dt, c.accel_sigma_mps2)
            tr.matched = False
            tr.age += 1
        singles = [measure_group(edges, [j], cl.nearest[:2], cl.nearest_range_m, None, c) for j, cl in enumerate(clusters)]
        members, fresh = self._assign(pose, clusters, singles)
        for i, js in members.items():
            self._correct(self.tracks[i], pose, clusters, edges, js)
        for tr in self.tracks:
            if not tr.matched:
                tr.misses += 1
        self.tracks += [self._start(clusters[j], singles[j], pose) for j in fresh]
        for tr in self.tracks:
            self._judge_static(tr)
        ended: set[int] = set()
        self._drop(ended)
        return [self._snapshot(tr) for tr in self.tracks], ended

    def _assign(self, pose: tuple, clusters: list[Cluster], singles: list[Measurement]) -> tuple[dict[int, list[int]], list[int]]:
        """Which clusters belong to which track. Tracks that were seen in the last frame and are confirmed choose first, then the
        others (the ones that were lost and the new ones) choose among the clusters that are left. Returns the clusters of every
        track that has any, and the clusters nobody claimed."""
        predicted = np.array([tr.state[:2] for tr in self.tracks]).reshape(-1, 2)
        pos_cov = np.array([tr.cov[:2, :2] for tr in self.tracks]).reshape(-1, 2, 2)
        measured = vehicle_to_world(np.array([m.centre for m in singles]).reshape(-1, 2), pose)
        meas_cov = np.array([_to_world(m.cov, pose) for m in singles]).reshape(-1, 2, 2)
        established = [i for i, tr in enumerate(self.tracks) if tr.misses == 0 and tr.hits >= self.config.confirm_hits]
        others = [i for i in range(len(self.tracks)) if i not in established]
        pairs = match_in_rounds([established, others], predicted, pos_cov, measured, meas_cov, self.config.gate_chi2)
        members = {i: [j] for i, j in pairs}
        taken = {j for _, j in pairs}
        leftover = [j for j in range(len(clusters)) if j not in taken]

        box_min = np.array([cl.box_min[:2] for cl in clusters]).reshape(-1, 2)
        box_max = np.array([cl.box_max[:2] for cl in clusters]).reshape(-1, 2)
        matched_extent = np.zeros(len(self.tracks))
        for i, j in pairs:
            matched_extent[i] = float(np.max(box_max[j] - box_min[j]))
        extent = np.array([tr.extent for tr in self.tracks])
        joined = attach(leftover, box_min, box_max, world_to_vehicle(predicted, pose), extent, matched_extent, self.config)
        for j, i in joined.items():
            members.setdefault(i, []).append(j)
        return members, [j for j in leftover if j not in joined]

    def _correct(self, tr: Tracked, pose: tuple, clusters: list[Cluster], edges: Edges, members: list[int]) -> None:
        """Corrects a track with the clusters that together are its object."""
        c = self.config
        nearest = min(members, key=lambda j: clusters[j].nearest_range_m)
        m = measure_group(edges, members, clusters[nearest].nearest[:2], clusters[nearest].nearest_range_m, tr.width, c)
        tr.state, tr.cov = update(tr.state, tr.cov, vehicle_to_world(m.centre, pose), _to_world(m.cov, pose))
        tr.box_min = np.min([clusters[j].box_min for j in members], axis=0)
        tr.box_max = np.max([clusters[j].box_max for j in members], axis=0)
        tr.nearest = clusters[nearest].nearest
        tr.extent = max(float(np.max(tr.box_max[:2] - tr.box_min[:2])), 0.95 * tr.extent, c.min_extent_m)
        if m.width_m is not None:
            tr.width = m.width_m if tr.width is None else 0.5 * (tr.width + m.width_m)
        tr.kind, tr.hits, tr.misses, tr.matched = m.kind, tr.hits + 1, 0, True

    def _start(self, cluster: Cluster, single: Measurement, pose: tuple) -> Tracked:
        c = self.config
        z = vehicle_to_world(single.centre, pose)
        cov = np.zeros((4, 4))
        cov[:2, :2] = _to_world(single.cov, pose)
        cov[2, 2] = cov[3, 3] = c.initial_speed_sigma_mps ** 2
        tracked = Tracked(self.next_id, np.array([z[0], z[1], 0.0, 0.0]), cov, max(float(np.max(cluster.box_max[:2] - cluster.box_min[:2])), c.min_extent_m),
                          single.width_m, cluster.box_min, cluster.box_max, cluster.nearest, single.kind)
        self.next_id += 1
        return tracked

    def _judge_static(self, tr: Tracked) -> None:
        """Counts the matched frames in a row in which the speed is small and well known. One frame that is not ends the count."""
        if not tr.matched:
            return
        c = self.config
        speed = float(np.hypot(tr.state[2], tr.state[3]))
        sigma = float(np.sqrt((tr.cov[2, 2] + tr.cov[3, 3]) / 2.0))
        calm = speed < c.static_max_speed_mps and sigma < c.static_max_sigma_mps
        tr.static_frames = tr.static_frames + 1 if calm else 0

    def _drop(self, ended: set[int]) -> None:
        """Ends the tracks that were lost for too long, and the ones that sit inside another track and move with it."""
        c = self.config
        for tr in self.tracks:
            if tr.matched:
                tr.merge_votes = 0
                continue
            shares = any(o.matched and np.hypot(*(o.state[:2] - tr.state[:2])) <= (o.extent + tr.extent) / 2.0
                         and np.hypot(*(o.state[2:] - tr.state[2:])) <= c.merge_speed_mps for o in self.tracks)
            tr.merge_votes = tr.merge_votes + 1 if shares else 0
        kept = []
        for tr in self.tracks:
            limit = c.max_misses if tr.hits >= c.confirm_hits else c.max_misses_tentative
            if tr.misses > limit or tr.merge_votes >= c.merge_frames:
                ended.add(tr.id)
            else:
                kept.append(tr)
        self.tracks = kept

    def _snapshot(self, tr: Tracked) -> Track:
        c = self.config
        return Track(tr.id, tr.state[:2].copy(), tr.state[2:].copy(), float(np.sqrt((tr.cov[2, 2] + tr.cov[3, 3]) / 2.0)),
                     tr.cov[2:, 2:].copy(), tr.hits >= c.confirm_hits, tr.static_frames >= c.static_confirm_frames, tr.misses, tr.age, tr.extent,
                     tr.box_min, tr.box_max, tr.nearest, tr.kind)


def _to_world(cov: np.ndarray, pose: tuple) -> np.ndarray:
    """A 2 x 2 covariance written in the vehicle frame, written in the world frame."""
    axes = rotate_to_world(np.eye(2), pose)       # rows: the two axes of the car, in the world frame
    return axes.T @ cov @ axes