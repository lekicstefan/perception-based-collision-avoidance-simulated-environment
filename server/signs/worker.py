from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from server.communication import protocol as P
from server.signs.classifier import Classifier
from server.signs.crop import square_crop


class Item(NamedTuple):
    """One cluster to look at."""
    box: tuple[int, int, int, int]
    position: np.ndarray       # world x, y of the point of the cluster closest to the sensor
    range_m: float
    window: tuple[int, int, int]               # left, top and side of the square that is cut out of the picture around the box
    u_range: tuple[float, float] | None        # where the box of the cluster itself lies across the picture, in pixels


@dataclass(frozen=True)
class Job:
    """One camera picture with the crops to read. Everything in it is a copy: the worker may take longer than the frame."""
    frame_id: int
    t: float                   # capture time
    camera: P.CameraPayload
    items: list[Item]


@dataclass(frozen=True)
class Result:
    job: Job
    probabilities: np.ndarray | None    # one row per item
    places: np.ndarray | None           # one row per item: where the network sees the sign, u and v from 0 to 1 across its square
    ms: float
    error: str | None = None


def read(job: Job, classifier: Classifier) -> Result:
    """Decodes the picture, cuts out the crops and gives every crop to the network."""
    started = time.perf_counter()
    try:
        rgb = P.camera_to_rgb(job.camera)
        probabilities, places = classifier.readings([square_crop(rgb, item.box) for item in job.items])
        return Result(job, probabilities, places, (time.perf_counter() - started) * 1000.0)
    except Exception as e:      # a failure here must not stop the pipeline
        return Result(job, None, None, (time.perf_counter() - started) * 1000.0, f"{type(e).__name__}: {e}")


class SignWorker:
    """Reads the pictures in a thread of its own. It holds one waiting job: when a new picture comes while the worker is busy, the waiting one
    is dropped, so the worker never falls behind and the pipeline never waits for it."""

    def __init__(self, classifier: Classifier):
        self.classifier = classifier
        self.dropped = 0
        self._waiting: Job | None = None
        self._done: deque[Result] = deque()
        self._signal = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name="signs", daemon=True)
        self._thread.start()

    def submit(self, job: Job) -> None:
        with self._signal:
            if self._waiting is not None:
                self.dropped += 1
            self._waiting = job
            self._signal.notify()

    def poll(self) -> list[Result]:
        """The results that are ready, oldest first."""
        results = []
        while self._done:
            results.append(self._done.popleft())
        return results

    def close(self) -> None:
        with self._signal:
            self._closed = True
            self._signal.notify()

    def _loop(self) -> None:
        torch.set_num_threads(1)       # the setting is per thread: the network must not take the cores of the pipeline
        while True:
            with self._signal:
                while self._waiting is None and not self._closed:
                    self._signal.wait()
                if self._closed:
                    return
                job, self._waiting = self._waiting, None
            self._done.append(read(job, self.classifier))