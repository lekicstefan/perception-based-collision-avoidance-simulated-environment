import argparse
import sys
from pathlib import Path

import numpy as np

from server.signs.classes import NAMES


def main() -> None:
    ap = argparse.ArgumentParser(description="The signs the sign stage confirmed in a run, and how fast the network was.")
    ap.add_argument("run")
    args = ap.parse_args()
    run = Path(args.run) / "python"
    frames, jobs = run / "sign_frames.npz", run / "sign_jobs.npz"
    if not frames.exists():
        sys.exit(f"no {frames}: no sign was confirmed in this run, or the signs stage was off")
    z = np.load(frames)
    t, rows, counts = z["t"], z["rows"], z["counts"]
    scan_of = np.repeat(np.arange(len(t)), counts)
    if jobs.exists():
        j = np.load(jobs)["rows"]
        print(f"{len(j)} pictures read. Per picture: {j[:, 1].mean():.1f} crops, {j[:, 2].mean():.0f} ms on average, {j[:, 2].max():.0f} ms at most; "
              f"the answer joined the pipeline {j[:, 3].mean():.1f} frames after the picture, {int(j[:, 3].max())} at most; {int(j[:, 4].sum())} failed.")
    print(f"\n{len(np.unique(rows[:, 0]))} signs confirmed (id: class, ...):")
    for sid in np.unique(rows[:, 0]):
        mine = rows[:, 0] == sid
        sign_rows, times = rows[mine], t[scan_of[mine]]
        for label in np.unique(sign_rows[:, 1]):
            part = sign_rows[:, 1] == label
            first = int(np.flatnonzero(part & (sign_rows[:, 5] == 1))[0]) if np.any(part & (sign_rows[:, 5] == 1)) else int(np.flatnonzero(part)[0])
            last = int(np.flatnonzero(part)[-1])
            print(f"  {int(sid)}: {NAMES[int(label)]}. Confirmed in the scan at t = {times[first]:.1f} s, {sign_rows[first, 2]:.1f} m ahead "
                  f"(from the picture of t = {sign_rows[first, 7]:.1f} s, probability {sign_rows[first, 4]:.2f}); "
                  f"last reported at t = {times[last]:.1f} s, {sign_rows[last, 2]:.1f} m ahead.")


if __name__ == "__main__":
    main()