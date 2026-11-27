from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from server.geometry.calibration import Calibration
from server.geometry.frames import vehicle_to_world, world_to_vehicle
from server.communication import protocol as P
from server.pipeline.frame import Frame
from server.recording.debug_config import DebugConfig
from server.signs.classes import BACKGROUND
from server.signs.classifier import Classifier
from server.signs.config import SignsConfig
from server.signs.crop import crop_box_of, projected_box, square_window
from server.signs.memory import SignMemory
from server.signs.readings import Reading, group_readings
from server.signs.recorder import SignRecorder
from server.signs.sign import Sign
from server.signs.worker import Item, Job, Result, SignWorker, read


class SignStage:
    """Finds the road signs. Every frame the crops of the clusters go to the sign network, which runs beside the pipeline: its answer for a picture
    joins the pipeline in a later frame, when it is ready. What it finds is kept in the world frame, so an answer that arrives late is still valid."""
    name = "signs"

    def __init__(self, calibration: Calibration, config: SignsConfig, debug: DebugConfig):
        path = Path(config.model_path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: train the sign network first (python -m server.signs.training.train) or set signs.enabled to false")
        torch.set_num_threads(1)       # for the sync mode; the worker thread sets its own
        self.calibration, self.config = calibration, config
        self.classifier = Classifier(path)
        self.worker = SignWorker(self.classifier) if config.asynchronous else None
        self.memory = SignMemory(config)
        self.recorder = SignRecorder(debug)
        self.failed = 0
        self.rejected = 0          # readings dropped because the sign was seen beside the cluster, not on it

    def process(self, frame: Frame) -> None:
        results = self.worker.poll() if self.worker else []
        job = self._job(frame)
        if job is not None:
            if self.worker:
                self.worker.submit(job)
            else:
                results.append(read(job, self.classifier))
        newly: set[int] = set()
        for result in results:
            newly |= self._join(result, frame.bundle.frame_id)
        frame.signs = self._signs(frame.image.pose)
        self.recorder.add(frame.header.t, frame.signs, newly)

    def _job(self, frame: Frame) -> Job | None:
        """The picture of this frame with the crop of every cluster that is near enough and in view, the nearest first."""
        camera = frame.bundle.camera
        if camera is None or not frame.clusters:
            return None
        c, pose = self.config, frame.image.pose
        items = []
        for cluster in sorted(frame.clusters, key=lambda cl: cl.nearest_range_m):
            if cluster.nearest_range_m > c.max_range_m or len(items) >= c.max_clusters:
                break
            box = crop_box_of(self.calibration, cluster.box_min, cluster.box_max, c.z_low_m, c.z_high_m, camera.width, camera.height)
            if box is not None:
                tight = projected_box(self.calibration, cluster.box_min, cluster.box_max, float(cluster.box_min[2]), float(cluster.box_max[2]))
                items.append(Item(box, vehicle_to_world(cluster.nearest[:2], pose), cluster.nearest_range_m, square_window(box),
                                  (tight[0], tight[2]) if tight else None))
        if not items:
            return None
        return Job(frame.bundle.frame_id, frame.header.t, P.CameraPayload(camera.width, camera.height, camera.format, memoryview(bytes(camera.data))), items)

    def _join(self, result: Result, frame_id: int) -> set[int]:
        """The answer for an earlier picture joins the memory."""
        self.recorder.add_job(result, frame_id - result.job.frame_id)
        if result.error is not None:
            if not self.failed:
                print(f"signs: reading a picture failed ({result.error}); further failures are counted in sign_jobs.npz")
            self.failed += 1
            return set()
        readings = []
        for item, p, place in zip(result.job.items, result.probabilities, result.places):
            if self._beside_m(item, place) > self.config.max_side_offset_m:
                self.rejected += int(p[:BACKGROUND].max() >= self.config.link_probability)
                continue
            readings.append(Reading(item.box, item.position, item.range_m, p))
        groups = group_readings(readings, self.config.link_probability, self.config.overlap_fraction)
        return self.memory.update(result.job.t, groups)

    def _beside_m(self, item: Item, place: np.ndarray) -> float:
        """How far, in metres at the range of the cluster, the place where the network sees the sign lies beside the box of the cluster in the picture.
        Only the sideways position counts: the plate of a sign often sits above the highest lidar hit of its pole."""
        if item.u_range is None:
            return 0.0
        left, _, side = item.window
        u = left + float(place[0]) * side
        return max(item.u_range[0] - u, u - item.u_range[1], 0.0) * item.range_m / self.calibration.camera.fx

    def _signs(self, pose: tuple) -> list[Sign]:
        signs = []
        for e in self.memory.confirmed():
            x, y = world_to_vehicle(e.position, pose)
            signs.append(Sign(e.id, e.label, e.probability, e.position.copy(), float(x), float(y), e.seen, e.confirmed_t))
        return signs

    def save(self, run_dir: Path) -> None:
        if self.worker:
            self.worker.close()
            print(f"signs: {len(self.recorder.jobs)} pictures read, {self.worker.dropped} dropped because the network was busy, {self.rejected} readings rejected because the sign was beside the cluster. "
                  f"Report: python -m server.reports.sign_report {run_dir.parent.as_posix()}")
        self.recorder.save(run_dir)