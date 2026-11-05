import time

from server.pipeline.frame import Frame


class LoadStage:
    """Busy work that stands in for more processing, to test the timing."""
    name = "load"

    def __init__(self, ms: float):
        self.ms = ms

    def process(self, frame: Frame) -> None:
        end = time.perf_counter_ns() + int(self.ms * 1e6)
        while time.perf_counter_ns() < end:
            pass