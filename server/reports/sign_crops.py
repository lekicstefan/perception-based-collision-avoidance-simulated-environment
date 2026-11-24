import argparse
import sys
from pathlib import Path

import numpy as np

from server.communication import protocol as P
from server.geometry.calibration import Calibration
from server.reports.ground_report import choose
from server.signs.crop import crop_box, square_crop, square_window

TILE_COLUMNS = 6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--times", default=None, help="simulation times in seconds, for example 5,12.5,30: one picture of the kept scan nearest to each")
    ap.add_argument("--from", dest="start", type=float, default=None, help="first time (s) of a series of pictures, with --step")
    ap.add_argument("--to", dest="stop", type=float, default=None, help="last time (s) of the series, default the end of the run")
    ap.add_argument("--step", type=float, default=None, help="seconds between the pictures of the series")
    ap.add_argument("--max-range", type=float, default=45.0, help="only clusters whose nearest point is closer than this (m)")
    ap.add_argument("--z-low", type=float, default=0.5, help="the crop of a cluster starts this high above the ground (m)")
    ap.add_argument("--z-high", type=float, default=3.5, help="... and ends this high: a sign plate sits above the highest lidar hit of its pole")
    ap.add_argument("--tiles", type=int, default=30, help="the most crops on one picture, the nearest clusters first")
    args = ap.parse_args()
    run = Path(args.run) / "python"
    frames, objects = run / "ground_frames.npz", run / "object_frames.npz"
    if not frames.exists() or not objects.exists():
        sys.exit(f"no {frames} or {objects}: run the processor first")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    z, o = np.load(frames), np.load(objects)
    calibration = Calibration.from_json(str(z["calibration"]))
    width, height, fmt = (int(v) for v in z["camera_format"])
    offsets, cam_data, times = z["camera_offsets"], z["camera_data"], z["t"]
    object_times, summaries, object_offsets = o["t"], o["summaries"], np.concatenate([[0], np.cumsum(o["summary_counts"])])
    chosen = choose(times, args)
    print(f"camera {width} x {height} px, horizontal field of view {calibration.camera.horizontal_fov_deg:.0f} degrees. {len(chosen)} pictures:")
    for k in chosen:
        data = cam_data[offsets[k]:offsets[k + 1]]
        if not len(data):
            print(f"  t = {times[k]:.2f} s: no camera frame")
            continue
        rgb = P.camera_to_rgb(P.CameraPayload(width, height, P.CameraFormat(fmt), memoryview(data)))
        s = int(np.argmin(np.abs(object_times - times[k])))
        rows = sorted(summaries[object_offsets[s]:object_offsets[s + 1]].tolist(), key=lambda row: row[11])
        crops = []
        for row in rows:
            box = crop_box(calibration, row, args.z_low, args.z_high, width, height) if row[11] <= args.max_range else None
            if box is not None:
                crops.append((row, box))
        crops = crops[:args.tiles]
        print(f"  t = {times[k]:.2f} s, {len(crops)} clusters in view within {args.max_range:.0f} m (id: distance, cells, size x*y*z, crop in pixels):")
        for row, (x0, y0, x1, y1) in crops:
            print(f"    {int(row[0])}: {row[11]:.1f} m, {int(row[1])} cells, {row[8] - row[5]:.1f}*{row[9] - row[6]:.1f}*{row[10] - row[7]:.1f} m, {x1 - x0}*{y1 - y0} px")
        tile_rows = max(1, -(-len(crops) // TILE_COLUMNS))
        fig = plt.figure(figsize=(14, 8.0 + 2.3 * tile_rows))
        grid = fig.add_gridspec(tile_rows + 1, TILE_COLUMNS, height_ratios=[8.0] + [2.3] * tile_rows)
        ax = fig.add_subplot(grid[0, :])
        ax.imshow(rgb)
        ax.axis("off")
        fig.suptitle(f"t = {times[k]:.2f} s: teal = the box of every cluster, orange = the square the sign network gets (the tiles show it)")
        for n, (row, (x0, y0, x1, y1)) in enumerate(crops):
            left, top, side = square_window((x0, y0, x1, y1))
            ax.add_patch(Rectangle((left, top), side, side, fill=False, edgecolor="#fb8c00", linewidth=0.8, linestyle="--"))
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#00897b", linewidth=1.0))
            ax.text(x0, y0 - 2, str(int(row[0])), color="#ffd600", fontsize=7, fontweight="bold")
            tile = fig.add_subplot(grid[1 + n // TILE_COLUMNS, n % TILE_COLUMNS])
            tile.imshow(square_crop(rgb, (x0, y0, x1, y1)), interpolation="nearest")
            tile.set_title(f"{int(row[0])}: {row[11]:.0f} m, {int(row[1])} cells\nbox {x1 - x0} x {y1 - y0}, square {side} px", fontsize=8)
            tile.axis("off")
        out = run / f"signs_{times[k]:08.2f}s.png"
        fig.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"  {out}")


if __name__ == "__main__":
    main()