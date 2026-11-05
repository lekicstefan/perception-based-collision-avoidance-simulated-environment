from __future__ import annotations

from server.communication import protocol as P
from server.communication.transport import Incoming
from server.recording.run_log import RunLog


class LatencyLog:
    """One row per answered bundle with the time stamp of every hop, for reports/latency_report.py."""
    COLUMNS = ["t_ms", "capture_ns", "built_ns", "sent_ns", "recv_ns", "parsed_ns", "done_ns", "cmd_sent_ns", "bytes"]

    def __init__(self, run_log: RunLog):
        self.table = run_log.table("latency", self.COLUMNS)

    @property
    def rows(self) -> int:
        return self.table.rows

    def add(self, incoming: Incoming, bundle: P.Bundle, parsed_ns: int, done_ns: int, cmd_sent_ns: int) -> None:
        self.table.row(round(incoming.header.t * 1000), bundle.capture_ns, bundle.built_ns, bundle.sent_ns,
                       incoming.recv_ns, parsed_ns, done_ns, cmd_sent_ns, len(incoming.raw))