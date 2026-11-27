import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from server.communication import protocol as P
from server.geometry.calibration import Calibration
from server.signs.crop import crop_box, square_crop


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run folders, for example runs/track3")
    ap.add_argument("--out", default="signs_data/background", help="where the crops go, one picture each")
    ap.add_argument("--every", type=int, default=3, help="use every this many kept scans: neighbouring ones show the same things")
    ap.add_argument("--max-range", type=float, default=45.0, help="only clusters whose nearest point is closer than this (m)")
    ap.add_argument("--z-low", type=float, default=0.5, help="the crop of a cluster starts this high above the ground (m)")
    ap.add_argument("--z-high", type=float, default=3.5, help="... and ends this high (m)")
    ap.add_argument("--min-px", type=int, default=12, help="skip crops with a shorter side than this")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in args.runs:
        run = Path(name) / "python"
        frames, objects = run / "ground_frames.npz", run / "object_frames.npz"
        if not frames.exists() or not objects.exists():
            sys.exit(f"no {frames} or {objects}: run the processor first")
        z, o = np.load(frames), np.load(objects)
        calibration = Calibration.from_json(str(z["calibration"]))
        width, height, fmt = (int(v) for v in z["camera_format"])
        offsets, cam_data, times = z["camera_offsets"], z["camera_data"], z["t"]
        object_times, summaries, object_offsets = o["t"], o["summaries"], np.concatenate([[0], np.cumsum(o["summary_counts"])])
        count = 0
        for k in range(0, len(times), args.every):
            data = cam_data[offsets[k]:offsets[k + 1]]
            if not len(data):
                continue
            rgb = P.camera_to_rgb(P.CameraPayload(width, height, P.CameraFormat(fmt), memoryview(data)))
            s = int(np.argmin(np.abs(object_times - times[k])))
            for row in summaries[object_offsets[s]:object_offsets[s + 1]].tolist():
                box = crop_box(calibration, row, args.z_low, args.z_high, width, height) if row[11] <= args.max_range else None
                if box is None:
                    continue
                crop = square_crop(rgb, box)
                if crop.shape[0] < args.min_px:
                    continue
                Image.fromarray(crop).save(out / f"{Path(name).name}_{k:05d}_{int(row[0]):03d}.png")
                count += 1
        print(f"{name}: {count} crops")
        total += count
    print(f"{total} crops in {out}")


if __name__ == "__main__":
    main()