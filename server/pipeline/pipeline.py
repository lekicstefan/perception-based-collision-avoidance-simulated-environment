from __future__ import annotations

import time

from server.communication import protocol as P
from server.pipeline.frame import Frame
from server.recording.run_log import RunLog


class Pipeline:
    """The stages in order. Each gets the same Frame; the time of every stage goes to python/stages.csv."""

    def __init__(self, stages: list, run_log: RunLog):
        self.stages = stages
        self.run_dir = run_log.dir
        self.table = run_log.table("stages", ["t_ms"] + [s.name for s in stages])

    def run(self, frame: Frame) -> P.StopMessage | None:
        ms = []
        for s in self.stages:
            start = time.perf_counter_ns()
            s.process(frame)
            ms.append(f"{(time.perf_counter_ns() - start) / 1e6:.2f}")
        self.table.row(round(frame.header.t * 1000), *ms)
        return frame.message

    def save(self) -> None:
        for s in self.stages:
            if hasattr(s, "save"):
                s.save(self.run_dir)