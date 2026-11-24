from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

from server.communication import protocol as P
from server.communication.transport import Incoming, Link, LinkTimeout
from server.pipeline.config import ProcessorConfig
from server.pipeline.frame import Frame
from server.pipeline.pipeline import Pipeline
from server.pipeline.stages import build_stages
from server.recording.latency_log import LatencyLog
from server.recording.run_log import RunLog


class Session:
    """One run of the simulation: handshake, answer every bundle, save the logs."""

    def __init__(self, args: argparse.Namespace, config: ProcessorConfig):
        self.args = args
        self.config = config
        self.link = Link()
        self.run_dir: Path | None = None
        self.run_log: RunLog | None = None
        self.latency: LatencyLog | None = None
        self.pipeline: Pipeline | None = None

    def run(self) -> str:
        """Returns how the run ended: ended, interrupted or timeout."""
        status = "ended"
        try:
            self.start()
            self.serve()
        except KeyboardInterrupt:
            print("\ninterrupted")
            status = "interrupted"
        except LinkTimeout as e:
            print(f"LINK TIMEOUT: {e}")
            status = "timeout"
        finally:
            self.finish()
        return status

    def start(self) -> None:
        self.run_dir = RunLog.new_run_dir(self.args.name)
        print("\nwaiting for HELLO from Unity (press Play now) ...")
        self.link.handshake(run_dir=self.run_dir.as_posix(), timeout=float("inf") if self.args.loop else 120.0)
        self.run_log = RunLog(self.run_dir)
        self.run_log.write_meta(load_ms=self.args.load_ms, pin=self.args.pin, script=self.args.script, config=dataclasses.asdict(self.config))
        self.latency = LatencyLog(self.run_log)
        print(f"handshake done, calibration id {self.link.calibration_id}, logging to {self.run_log.dir}")
        stages = build_stages(self.link.calibration, self.config, self.args.script, self.args.load_ms)
        self.pipeline = Pipeline(stages, self.run_log)

    def serve(self) -> None:
        started = time.monotonic()
        while not self.link.ended:
            self.link.check_alive()
            for incoming in self.link.receive(50):
                if incoming.header.type == P.MsgType.BUNDLE:
                    self.answer(incoming)
            if self.args.seconds is not None and time.monotonic() - started > self.args.seconds:
                break

    def answer(self, incoming: Incoming) -> None:
        """Every bundle gets exactly one command back."""
        bundle = P.parse_bundle(incoming.raw, incoming.header)
        parsed = time.perf_counter_ns()
        frame = self.pipeline.run(Frame(incoming.header, bundle))
        done = time.perf_counter_ns()
        self.link.send_command(P.Command(data_timestamp=incoming.header.t, message=frame.message, sign=frame.sign_message))
        sent = time.perf_counter_ns()
        self.latency.add(incoming, bundle, parsed, done, sent)

    def finish(self) -> None:
        self.link.receive(200)        # collect what is still in flight before the summary
        print(self.link.summary())
        if self.pipeline is not None:
            self.pipeline.save()
        if self.latency is not None:
            self.run_log.close()
            print(f"{self.latency.rows} bundles answered. Report: python -m server.reports.latency_report {self.run_dir.as_posix()}")
        self.link.close()