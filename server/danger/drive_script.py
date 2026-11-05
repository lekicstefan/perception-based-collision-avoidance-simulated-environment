from server.pipeline.frame import Frame


class DriveScript:
    """Stand-in for the danger assessment: raises, tightens and drops risks on a timeline (for the drive_test scenario)."""
    name = "script"

    def __init__(self):
        self.risks: dict[int, float] = {}
        self.fired = set()

    def process(self, frame: Frame) -> None:
        t, odometer, risks = frame.header.t, frame.bundle.odometer, self.risks
        if self.once("add1", t, 2.0):
            risks[1] = odometer + 110.0
        if self.once("add2", t, 5.0):
            risks[2] = risks[1] + 10.0
        if self.once("rm2", t, 18.0):
            self.gone(2, frame)
        if self.once("rm1", t, 20.0):
            self.gone(1, frame)
        if self.once("add3", t, 24.0):
            risks[3] = odometer + 45.0
        if self.once("tighten3", t, 26.0):
            risks[3] -= 8.0
        if self.once("loosen3", t, 28.0):
            risks[3] += 5.0
        if self.once("rm3", t, 34.0):
            self.gone(3, frame)
        frame.risks = dict(risks)

    def once(self, name: str, t: float, at: float) -> bool:
        if t >= at and name not in self.fired:
            self.fired.add(name)
            return True
        return False

    def gone(self, object_id: int, frame: Frame) -> None:
        self.risks.pop(object_id, None)
        frame.removed.add(object_id)