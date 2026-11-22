import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    args = ap.parse_args()
    run = Path(args.run) / "python"
    collisions, responses = run / "collision_frames.npz", run / "response_frames.npz"
    if not collisions.exists() or not responses.exists():
        sys.exit(f"no {collisions} or {responses}: run the processor first")
    c, r = np.load(collisions), np.load(responses)
    if len(c["t"]) != len(r["t"]):
        sys.exit("the collision and response recordings do not hold the same scans")
    c_rows, r_rows = _split(c), _split(r)
    print("time    object  contact in   distance   message")
    last_second = None
    for t, hits, pool in zip(c["t"], c_rows, r_rows):
        messages = {int(row[0]): row for row in pool}
        lines = [_collision(row, messages.get(int(row[0]))) for row in hits]
        seen = {int(row[0]) for row in hits}
        lines += [f"T{oid:<5d} ACTIVE, no collision in this frame" for oid, m in messages.items() if m[2] and oid not in seen]
        if not lines:
            continue
        if last_second is not None and int(t) != last_second:
            print()
        last_second = int(t)
        for i, line in enumerate(lines):
            print(f"{t:6.2f}  " + line if i == 0 else f"{'':8s}" + line)


def _split(z) -> list[np.ndarray]:
    return np.split(z["rows"], np.cumsum(z["counts"])[:-1])


def _collision(row: np.ndarray, message: np.ndarray | None) -> str:
    head = f"T{int(row[0]):<5d} {row[1]:6.1f} s   {row[3]:7.1f} m   "
    if message is None:
        return head + "no message"
    status = "ACTIVE" if message[2] else f"{int(message[1])} fr"
    return head + f"{status}, needs {message[4]:.1f} m/s2"


if __name__ == "__main__":
    main()