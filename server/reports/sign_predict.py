import argparse
import sys
from pathlib import Path

import numpy as np

from server.communication import protocol as P
from server.geometry.calibration import Calibration
from server.reports.ground_report import choose
from server.signs.classes import BACKGROUND
from server.signs.classifier import Classifier
from server.signs.crop import crop_box, projected_box, square_crop, square_window


def main() -> None:
    ap = argparse.ArgumentParser(description="What the sign network says about the crop of every cluster of a recorded run.")
    ap.add_argument("run")
    ap.add_argument("--model", default="models/signs/signs.pt")
    ap.add_argument("--times", default=None, help="simulation times in seconds, for example 5,12.5,30")
    ap.add_argument("--from", dest="start", type=float, default=None)
    ap.add_argument("--to", dest="stop", type=float, default=None)
    ap.add_argument("--step", type=float, default=None)
    ap.add_argument("--max-range", type=float, default=45.0)
    ap.add_argument("--z-low", type=float, default=0.5)
    ap.add_argument("--z-high", type=float, default=3.5)
    ap.add_argument("--min-prob", type=float, default=0.2, help="a cluster is listed when the probability of some sign is at least this")
    args = ap.parse_args()
    run = Path(args.run) / "python"
    frames, objects = run / "ground_frames.npz", run / "object_frames.npz"
    if not frames.exists() or not objects.exists():
        sys.exit(f"no {frames} or {objects}: run the processor first")
    classifier = Classifier(Path(args.model))
    z, o = np.load(frames), np.load(objects)
    calibration = Calibration.from_json(str(z["calibration"]))
    width, height, fmt = (int(v) for v in z["camera_format"])
    offsets, cam_data, times = z["camera_offsets"], z["camera_data"], z["t"]
    object_times, summaries, object_offsets = o["t"], o["summaries"], np.concatenate([[0], np.cumsum(o["summary_counts"])])
    chosen = choose(times, args)
    print(f"{len(chosen)} scans. Listed: clusters where some sign has a probability of at least {args.min_prob:.2f} (id: distance, cells, reading).")
    clusters = signs = 0
    for k in chosen:
        data = cam_data[offsets[k]:offsets[k + 1]]
        if not len(data):
            continue
        rgb = P.camera_to_rgb(P.CameraPayload(width, height, P.CameraFormat(fmt), memoryview(data)))
        s = int(np.argmin(np.abs(object_times - times[k])))
        rows, crops, windows = [], [], []
        for row in sorted(summaries[object_offsets[s]:object_offsets[s + 1]].tolist(), key=lambda r: r[11]):
            box = crop_box(calibration, row, args.z_low, args.z_high, width, height) if row[11] <= args.max_range else None
            if box is not None:
                rows.append(row)
                crops.append(square_crop(rgb, box))
                windows.append(square_window(box))
        probs, places = classifier.readings(crops)
        clusters += len(rows)
        lines = []
        for row, p, place, (left, top, side) in zip(rows, probs, places, windows):
            best = int(np.argmax(p[:BACKGROUND]))
            if p[best] >= args.min_prob:
                reading = "READ " if p.argmax() == best else "below not-a-sign, "
                u, v = left + place[0] * side, top + place[1] * side
                lines.append(f"    {int(row[0])}: {row[11]:.1f} m, {int(row[1])} cells: {reading}{classifier.names[best]} {p[best]:.2f}, "
                             f"sign seen at pixel ({u:.0f}, {v:.0f}): {_where(calibration, row, u, v)}")
                signs += int(p.argmax() == best)
        print(f"  t = {times[k]:.2f} s, {len(rows)} clusters" + (":" if lines else ", no sign"))
        print("\n".join(lines))
    print(f"{clusters} clusters in {len(chosen)} scans, {signs} read as a sign")


def _where(calibration: Calibration, row: list, u: float, v: float) -> str:
    """Where the network sees the sign, compared with the box of the cluster in the picture (metres at the range of the cluster): how far beside the
    box it is (0 when it is within its width), and how far above its top (negative: below the top)."""
    box = projected_box(calibration, row[5:8], row[8:11], row[7], row[10])
    if box is None:
        return "unknown"
    depth = max(row[11], 1.0)
    beside = max(box[0] - u, u - box[2], 0.0) * depth / calibration.camera.fx
    above = (box[1] - v) * depth / calibration.camera.fy
    return f"{beside:.1f} m beside the cluster, {above:+.1f} m above its top"


if __name__ == "__main__":
    main()