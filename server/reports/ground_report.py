import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from server.communication import protocol as P
from server.geometry.calibration import Calibration
from server.input.lidar_geometry import LidarGeometry
from server.preprocessing.ground.reasons import REASON_NAMES
from server.preprocessing.labels import BUILDING, GROUND, NONE, OTHER
from server.reports.picture import COLOURS, Scan, collision_summary, draw_objects, draw_overview, response_summary, track_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--times", default=None, help="simulation times in seconds, for example 5,12.5,30: one picture of the kept scan nearest to each")
    ap.add_argument("--from", dest="start", type=float, default=None, help="first time (s) of a series of pictures, with --step")
    ap.add_argument("--to", dest="stop", type=float, default=None, help="last time (s) of the series, default the end of the run")
    ap.add_argument("--step", type=float, default=None, help="seconds between the pictures of the series")
    ap.add_argument("--tint", type=float, default=0.40, help="how strongly the camera picture is tinted by the labels, 0 to 1")
    ap.add_argument("--reach", type=float, default=6.0, help="pixels around a lidar point that take its tint")
    args = ap.parse_args()
    run = Path(args.run) / "python"
    stages, frames, building = run / "stages.csv", run / "ground_frames.npz", run / "building_surfaces.npz"
    objects_file = run / "object_frames.npz"
    if not stages.exists() or not frames.exists():
        sys.exit(f"no {stages} or {frames}: run the processor first")

    with open(stages, newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"{len(rows)} scans. Time per stage (ms):")
    print("stage            median     p97     max")
    total = np.zeros(len(rows))
    for name in [k for k in rows[0] if k != "t_ms"]:
        ms = np.array([float(r[name]) for r in rows])
        total += ms
        print(f"{name:14s} {np.median(ms):8.2f} {np.percentile(ms, 97):7.2f} {ms.max():7.2f}")
    print(f"{'all stages':14s} {np.median(total):8.2f} {np.percentile(total, 97):7.2f} {total.max():7.2f}\n")

    z = np.load(frames)
    ranges, labels, reasons, el, az, mount, times = z["ranges"], z["labels"], z["reasons"], z["elevations_deg"], z["azimuths_deg"], z["mount"], z["t"]
    n, nrows, ncols = labels.shape
    print(f"{n} kept scans, {times[0]:.1f} s to {times[-1]:.1f} s. Rows are counted from the bottom (1 = lowest beam). Percent of all cells of the row. No hit = no return or nothing hit within the maximum range.")
    print("row  elevation  flat ground at   ground   other  building   no hit      median distance of ground cells in the 40 middle columns")
    mid = slice(ncols // 2 - 20, ncols // 2 + 20)
    for i in range(nrows - 1, -1, -1):
        lab = labels[:, i]
        pct = [100.0 * np.mean(lab == k) for k in (GROUND, OTHER, BUILDING, NONE)]
        e = np.radians(el[i])
        flat = mount[2] / np.tan(-e) if e < 0 else float("inf")
        road = f"{flat:6.1f} m" if flat <= 100 else "     - "
        g = labels[:, i, mid] == GROUND
        dist = np.cos(e) * ranges[:, i, mid].astype(float) / 100.0
        med = f"{np.median(dist[g]):8.2f} m" if g.any() else "       -"
        print(f"{nrows - i:3d}  {el[i]:7.2f}°   {road}      {pct[0]:6.1f}%  {pct[1]:5.1f}%  {pct[2]:7.1f}%  {pct[3]:8.1f}%   {med}")
    print("\n'flat ground at' is where flat ground would meet the beam, measured from the sensor. Distances are from the sensor, not from the car.")

    r_all = ranges.astype(float) / 100.0
    e_rad, a_rad = np.radians(el)[:, None], np.radians(az)[None, :]
    height = mount[2] + r_all * np.sin(e_rad)
    fwd = mount[0] + r_all * np.cos(e_rad) * np.cos(a_rad)
    lat = mount[1] + r_all * np.cos(e_rad) * np.sin(a_rad)
    hit_all = (ranges != 0) & (ranges != 65535)
    sees = np.zeros(nrows, bool)
    sees[nrows - 18:] = True
    print("\nWhy cells in the 18 rows that can see the ground (rows 1 to 18) were called other, all kept scans:")
    inside = (labels == OTHER) & sees[None, :, None]
    for code in range(1, len(REASON_NAMES)):
        count = int(((reasons == code) & inside).sum())
        if count:
            print(f"  {count:5d}  {REASON_NAMES[code]}")
    print("\nThe first 25 of them in the first kept scan. Heights are above the plane of the car's wheels. 'below' is the next lower beam")
    print("in the same column, 'left' and 'right' are the neighbouring columns in the same row (height, G = ground, O = other, B = building, - = none).")
    print("row  col  azimuth  forward  lateral  height   reason   | below            | left             | right")

    def info(k, i, j):
        if i < 0 or i >= nrows or j < 0 or j >= ncols or not hit_all[k, i, j]:
            return "-"
        return f"{height[k, i, j]:+.2f} {'GOB'[labels[k, i, j] - 1]}"

    for i, j in list(zip(*np.nonzero(inside[0])))[:25]:
        below = next((info(0, ii, j) for ii in range(i + 1, nrows) if hit_all[0, ii, j]), "-")
        print(f"{nrows - i:3d} {j:4d} {az[j]:7.1f}° {fwd[0, i, j]:7.1f}  {lat[0, i, j]:7.1f}  {height[0, i, j]:+6.2f}   {REASON_NAMES[reasons[0, i, j]][:28]:28s} | {below:16s} | {info(0, i, j - 1):16s} | {info(0, i, j + 1)}")

    chosen = choose(times, args)
    if not chosen:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    calibration = Calibration.from_json(str(z["calibration"]))
    dirs = LidarGeometry(calibration.lidar).dirs_vehicle
    origin = calibration.lidar.mount.translation()
    cam_w, cam_h, cam_fmt = (int(v) for v in z["camera_format"])
    offsets, cam_data = z["camera_offsets"], z["camera_data"]
    surface_times = None
    if building.exists():
        b = np.load(building)
        surface_times, link_array, surface_array = b["t"], b["links"], b["surfaces"]
        link_offsets, surface_offsets = np.concatenate([[0], np.cumsum(b["link_counts"])]), np.concatenate([[0], np.cumsum(b["surface_counts"])])
    object_times = None
    if objects_file.exists():
        o = np.load(objects_file)
        object_times, object_ids, object_summaries = o["t"], o["ids"], o["summaries"]
        object_offsets = np.concatenate([[0], np.cumsum(o["summary_counts"])])
    track_times = None
    if (run / "track_frames.npz").exists():
        tf = np.load(run / "track_frames.npz")
        track_times, track_rows = tf["t"], tf["rows"]
        track_offsets = np.concatenate([[0], np.cumsum(tf["counts"])])
    risk_times = None
    if (run / "risk_frames.npz").exists():
        rf = np.load(run / "risk_frames.npz")
        risk_times, risk_rows = rf["t"], rf["rows"]
        risk_offsets = np.concatenate([[0], np.cumsum(rf["counts"])])
    collision_times = None
    if (run / "collision_frames.npz").exists():
        cf = np.load(run / "collision_frames.npz")
        collision_times, collision_rows, car = cf["t"], cf["rows"], cf["car"]
        collision_offsets = np.concatenate([[0], np.cumsum(cf["counts"])])
    response_times = None
    if (run / "response_frames.npz").exists():
        sf = np.load(run / "response_frames.npz")
        response_times, response_rows = sf["t"], sf["rows"]
        response_offsets = np.concatenate([[0], np.cumsum(sf["counts"])])
    print(f"\n{len(chosen)} pictures:")
    for k in chosen:
        data = cam_data[offsets[k]:offsets[k + 1]]
        camera = None
        if len(data):
            rgb = P.camera_to_rgb(P.CameraPayload(cam_w, cam_h, P.CameraFormat(cam_fmt), memoryview(data)))
            camera = tint_camera(rgb, labels[k], ranges[k], calibration, dirs, origin, args.tint, args.reach)
        scan = Scan(float(times[k]), labels[k], hit_all[k], lat[k], fwd[k], height[k], camera, args.tint)
        if surface_times is not None:
            s = int(np.argmin(np.abs(surface_times - times[k])))
            scan.links = link_array[link_offsets[s]:link_offsets[s + 1]]
            scan.surfaces = surface_array[surface_offsets[s]:surface_offsets[s + 1]]
            biggest = sorted(scan.surfaces.tolist(), key=lambda s_: -s_[2])[:8]
            print(f"  t = {times[k]:.2f} s, largest surfaces (m2, * = building, x = removed by the ground check): " + ", ".join(f"{a:.0f}{' *x'[int(st)]}".rstrip() for _, _, a, st in biggest))
        if object_times is not None:
            s = int(np.argmin(np.abs(object_times - times[k])))
            scan.cluster_ids = object_ids[s].astype(int)
            scan.clusters = object_summaries[object_offsets[s]:object_offsets[s + 1]]
            nearest_first = sorted(scan.clusters.tolist(), key=lambda row: row[11])[:6]
            print(f"  t = {times[k]:.2f} s, {len(scan.clusters)} objects, the nearest (id: cells, size x*y*z m, nearest point m): " + "; ".join(
                f"{int(row[0])}: {int(row[1])}, {row[8] - row[5]:.1f}*{row[9] - row[6]:.1f}*{row[10] - row[7]:.1f}, {row[11]:.1f}" for row in nearest_first))
        if track_times is not None:
            s = int(np.argmin(np.abs(track_times - times[k])))
            scan.tracks = track_rows[track_offsets[s]:track_offsets[s + 1]]
            print(track_summary(scan.tracks))
        if risk_times is not None:
            s = int(np.argmin(np.abs(risk_times - times[k])))
            scan.risk_areas = risk_rows[risk_offsets[s]:risk_offsets[s + 1]]
        if collision_times is not None:
            s = int(np.argmin(np.abs(collision_times - times[k])))
            scan.collisions, scan.car = collision_rows[collision_offsets[s]:collision_offsets[s + 1]], car
            print(collision_summary(scan))
        if response_times is not None:
            s = int(np.argmin(np.abs(response_times - times[k])))
            scan.responses = response_rows[response_offsets[s]:response_offsets[s + 1]]
            print(response_summary(scan))
        pictures = [("ground", draw_overview)] + ([("objects", draw_objects)] if scan.cluster_ids is not None else [])
        for name, draw in pictures:
            fig = draw(scan)
            out = run / f"{name}_{times[k]:08.2f}s.png"
            fig.savefig(out, dpi=100, bbox_inches="tight")
            plt.close(fig)
            print(f"  {out}")


def choose(times: np.ndarray, args) -> list:
    """Indices of the kept scans to draw: the ones nearest to the asked times."""
    asked = []
    if args.times:
        asked += [float(t) for t in args.times.split(",")]
    if args.step is not None or args.start is not None or args.stop is not None:
        if args.step is None or args.step <= 0:
            sys.exit("--from and --to need a --step above 0")
        start = times[0] if args.start is None else args.start
        stop = times[-1] if args.stop is None else args.stop
        asked += list(np.arange(start, stop + 1e-9, args.step))
    if not asked:
        n = len(times)
        return sorted({0, n // 2, n - 1})
    return sorted({int(np.argmin(np.abs(times - t))) for t in asked})


def tint_camera(rgb, labels, ranges, calibration, dirs, origin, tint, reach):
    """Each lidar cell is projected into the camera picture (a cell with no return at the maximum range along its ray).
    Every pixel within reach pixels of a projected cell takes the tint of the nearest one."""
    from scipy.spatial import cKDTree
    h, w = rgb.shape[:2]
    hit = (ranges != 0) & (ranges != 65535)
    r = np.where(hit, ranges.astype(float) / 100.0, calibration.lidar.max_range_m)
    points = (origin + r[..., None] * dirs).reshape(-1, 3)
    u, v, depth = calibration.camera.project(points)
    ok = (depth > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    lab = labels.reshape(-1)[ok]
    tree = cKDTree(np.column_stack([u[ok], v[ok]]))
    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    dist, idx = tree.query(np.column_stack([xs.ravel(), ys.ravel()]), distance_upper_bound=reach)
    near = np.isfinite(dist)
    colour = np.zeros((h * w, 3))
    for kk, hexcolour in COLOURS.items():
        colour[near & (lab[np.minimum(idx, len(lab) - 1)] == kk)] = [int(hexcolour[i:i + 2], 16) for i in (1, 3, 5)]
    out = rgb.reshape(-1, 3).astype(float)
    out[near] = (1 - tint) * out[near] + tint * colour[near]
    return out.reshape(h, w, 3).astype(np.uint8)


if __name__ == "__main__":
    main()