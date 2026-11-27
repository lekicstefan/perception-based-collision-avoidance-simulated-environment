from __future__ import annotations

import colorsys
from dataclasses import dataclass

import numpy as np

from server.prediction.risk_area import outline
from server.preprocessing.labels import BUILDING, GROUND, NONE, OTHER

COLOURS = {NONE: "#bbbbbb", GROUND: "#2e9e4f", OTHER: "#d62728", BUILDING: "#1f5fd6"}
LABEL_NAMES = {GROUND: "ground", OTHER: "other", BUILDING: "building", NONE: "no return or nothing hit"}
STATE_COLOURS = {"moving": "black", "slow": "#2e7d32", "static": "#808080", "unknown": "#1565c0", "new": "#ef6c00"}
STATE_TEXT = {"moving": "moving, speed known", "slow": "speed known, under 0.5 m/s", "static": "static (strong evidence)",
              "unknown": "speed unknown (or poorly known)", "new": "new, not confirmed yet"}
UNKNOWN_SPEED_SIGMA = 1.0      # m/s: a track whose speed is known worse than this is drawn as "speed unknown"
MOVING_SPEED = 0.5             # m/s
RISK_COLOUR = (0.85, 0.1, 0.4)    # the risk areas
COLLISION_COLOUR = (0.8, 0.0, 0.0)    # the risk areas that lead to a collision
CAR_BOX = (-0.5, -0.95, 4.0, 0.95)    # x0, y0, x1, y1 of the car as drawn when the run has no collision data
START_COLOUR, END_COLOUR = "#00897b", "#e65100"    # the boxes of a risk area
NOTE_POINTS = 7                # the size of the text lists
ARROW_SECONDS = 1.0            # an arrow is as long as the distance the object moves in this time
VIEW_LATERAL, VIEW_FORWARD = (25, -25), (-10, 60)


@dataclass
class Scan:
    """Everything one picture needs, for one kept scan. Positions are in the vehicle frame."""
    t: float
    labels: np.ndarray
    hit: np.ndarray
    lat: np.ndarray                      # y of every cell, positive to the left
    fwd: np.ndarray                      # x of every cell, forward
    height: np.ndarray
    camera: np.ndarray | None
    tint: float
    links: np.ndarray | None = None
    surfaces: np.ndarray | None = None
    cluster_ids: np.ndarray | None = None
    clusters: np.ndarray | None = None
    tracks: np.ndarray | None = None
    risk_areas: np.ndarray | None = None
    collisions: np.ndarray | None = None
    responses: np.ndarray | None = None
    car: np.ndarray | None = None


def cluster_colours(count: int) -> np.ndarray:
    """One colour for every cluster number, none repeated: the hue steps by the golden ratio, so neighbouring numbers differ a lot,
    and the strength cycles through three looks."""
    looks = ((0.85, 0.90), (0.55, 1.00), (1.00, 0.65))
    return np.array([colorsys.hsv_to_rgb((i * 0.618033988749895) % 1.0, *looks[i % 3]) for i in range(count)])


def track_state(confirmed, static, speed: float, sigma: float) -> str:
    """How a track is drawn. A speed that is not known well is never drawn as moving or as static."""
    if not confirmed:
        return "new"
    if static:
        return "static"
    if sigma > UNKNOWN_SPEED_SIGMA:
        return "unknown"
    return "moving" if speed > MOVING_SPEED else "slow"


def collision_summary(scan: Scan) -> str:
    """The collisions of a scan as text: when, and where the object is, how it moves and what its box is (grown, then plain), all in the car's frame."""
    tracks = {int(r[0]): r for r in scan.tracks} if scan.tracks is not None else {}
    areas = {int(r[0]): r for r in scan.risk_areas} if scan.risk_areas is not None else {}
    text = f"  collisions: {len(scan.collisions)}"
    for c in scan.collisions:
        text += f"; T{int(c[0])} in {c[1]:.1f} s ({c[3]:.0f} m)"
        if int(c[0]) in tracks:
            t = tracks[int(c[0])]
            text += f", at {t[1]:.1f} ahead {t[2]:.1f} left, moving {t[3]:.1f} ahead {t[4]:.1f} left (m/s)"
        if int(c[0]) in areas:
            a = areas[int(c[0])]
            text += f", box now {_box_text(a[1:5])}, plain {_box_text(a[9:13])}"
    return text


def response_summary(scan: Scan) -> str:
    """The message pool of a scan as text: for each message its frames in a row (or ACTIVE), the distance to its stop position and the braking that needs."""
    text = f"  messages in the pool: {len(scan.responses)}"
    for r in scan.responses:
        text += f"; T{int(r[0])} {'ACTIVE' if r[2] else str(int(r[1])) + ' frames'}, stop {r[3]:.1f} m ahead, needs {r[4]:.1f} m/s2"
    return text


def _box_text(b: np.ndarray) -> str:
    return f"ahead {b[0]:.1f} to {b[2]:.1f}, left {b[1]:.1f} to {b[3]:.1f}"


def track_summary(rows: np.ndarray) -> str:
    states = [track_state(r[5], r[6], float(np.hypot(r[3], r[4])), r[10]) for r in rows]
    counts = {s: states.count(s) for s in STATE_COLOURS}
    moving = [f"T{int(r[0])} {np.hypot(r[3], r[4]):.1f} m/s" for r, s in zip(rows, states) if s == "moving"]
    return (f"  tracks: {len(rows)} ({counts['moving']} moving, {counts['slow']} slow, {counts['static']} static, "
            f"{counts['unknown']} speed unknown, {counts['new']} new); moving: " + ("; ".join(moving) or "none"))


# ------------------------------------------------------------------ the two pictures
def draw_overview(scan: Scan):
    """Labels: the camera, the lidar cells, the cells from above and from the side, and the building surfaces."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig = plt.figure(figsize=(14, 12.5))
    grid = fig.add_gridspec(3, 2, height_ratios=[0.95, 0.5, 1.9], hspace=0.3, wspace=0.12)
    camera, side = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    cells = fig.add_subplot(grid[1, :])
    labels_top, surfaces_top = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    _camera(camera, scan, f"Camera at t = {scan.t:.2f} s, tinted {scan.tint:.0%} by label")
    cells.imshow(scan.labels, cmap=ListedColormap([COLOURS[k] for k in (NONE, GROUND, OTHER, BUILDING)]), vmin=0, vmax=3, aspect="auto", interpolation="nearest")
    cells.set_title("Lidar cells by label (top row = highest beam, left = left of the car)", fontsize=10)
    cells.tick_params(labelsize=8)
    _top_view(labels_top, scan, "Labels from above")
    _top_view(surfaces_top, scan, "Building surfaces from above (numbers = area in m2)", faint=True)
    _surfaces(surfaces_top, scan)
    _side_view(side, scan)
    _label_legend(fig)
    return fig


def draw_objects(scan: Scan):
    """Clusters and tracks: the lidar cells and the view from above by cluster, and the tracks with their state."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    ids = scan.cluster_ids.astype(int)
    table = cluster_colours(max(int(ids.max()) + 1, 1))
    fig = plt.figure(figsize=(17, 10.5))
    grid = fig.add_gridspec(2, 3, height_ratios=[0.8, 2.0], width_ratios=[1, 1, 1.3], hspace=0.2, wspace=0.12)
    camera, cells = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1:])
    clusters_top, tracks_top, notes = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1]), fig.add_subplot(grid[1, 2])
    _camera(camera, scan, f"Camera at t = {scan.t:.2f} s")

    picture = np.tile(np.array(to_rgb(COLOURS[NONE])), (*ids.shape, 1))
    for kk in (GROUND, BUILDING):
        picture[scan.labels == kk] = to_rgb(COLOURS[kk])
    picture[(scan.labels == OTHER) & scan.hit] = to_rgb("#444444")
    picture[ids >= 0] = table[ids[ids >= 0]]
    cells.imshow(picture, aspect="auto", interpolation="nearest")
    cells.set_title("Lidar cells by cluster (dark grey = not in a cluster, green ground, blue building)", fontsize=10)
    cells.tick_params(labelsize=8)

    _top_view(clusters_top, scan, "Clusters from above (outline = box, number = cluster)", faint=True, labels=(GROUND, BUILDING))
    noise = scan.hit & (scan.labels == OTHER) & (ids < 0)
    clusters_top.scatter(scan.lat[noise], scan.fwd[noise], s=3, color="#444444", linewidths=0)
    inside = ids >= 0
    clusters_top.scatter(scan.lat[inside], scan.fwd[inside], s=5, c=table[ids[inside]], linewidths=0)
    _boxes(clusters_top, scan, table)

    _top_view(tracks_top, scan, "Tracks from above", faint=True, labels=(GROUND, BUILDING, OTHER), dim=True)
    _risk_areas(tracks_top, scan)
    _risk_boxes(tracks_top, scan)
    _collisions(tracks_top, scan)
    _tracks(tracks_top, scan)
    _notes(notes, scan)
    fig.suptitle(f"t = {scan.t:.2f} s: objects and tracks", fontsize=12)
    return fig


# ------------------------------------------------------------------ parts
def _camera(ax, scan: Scan, title: str) -> None:
    if scan.camera is not None:
        ax.imshow(scan.camera)
        ax.set_title(title, fontsize=10)
    else:
        ax.set_title("no camera frame kept for this scan", fontsize=10)
    ax.axis("off")


def _top_view(ax, scan: Scan, title: str, faint: bool = False, labels=(GROUND, OTHER, BUILDING), dim: bool = False) -> None:
    """Cells seen from above, with the car at the bottom. faint draws the ground and the buildings pale, dim all of it very pale."""
    from matplotlib.patches import Rectangle
    for kk in labels:
        m = scan.hit & (scan.labels == kk)
        alpha = 0.18 if dim else (0.3 if faint and kk != OTHER else 1.0)
        ax.scatter(scan.lat[m], scan.fwd[m], s=3, color=COLOURS[kk] if not dim else "#999999", alpha=alpha, linewidths=0)
    ax.set_xlim(*VIEW_LATERAL)
    ax.set_ylim(*VIEW_FORWARD)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("sideways (m), left is positive", fontsize=8)
    ax.set_ylabel("forward (m)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.3)
    x0, y0, x1, y1 = CAR_BOX if scan.car is None else scan.car
    ax.add_patch(Rectangle((y0, x0), y1 - y0, x1 - x0, color="black", alpha=0.55, zorder=5))


def _side_view(ax, scan: Scan) -> None:
    for kk in (GROUND, OTHER, BUILDING):
        m = scan.hit & (scan.labels == kk)
        ax.scatter(scan.fwd[m], scan.height[m], s=3, color=COLOURS[kk], linewidths=0)
    ax.set_xlim(0, 60)
    ax.set_ylim(-1, 4)
    ax.set_title("Side view", fontsize=10)
    ax.set_xlabel("forward (m)", fontsize=8)
    ax.set_ylabel("height (m)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.3)


def _surfaces(ax, scan: Scan) -> None:
    """The links between vertical lines: black = building, orange = removed by the ground check, grey = not a building."""
    if scan.links is None:
        return
    shade = {0: "#888888", 1: "black", 2: "tab:orange"}
    for x0, y0, x1, y1, status in sorted(scan.links.tolist(), key=lambda l: l[4] == 1):
        ax.plot([y0, y1], [x0, x1], color=shade[int(status)], linewidth=1.0 if status == 0 else 2.0)
    for cx, cy, area, status in scan.surfaces:
        if area >= 5.0:
            _label(ax, cy, cx, f"{area:.0f}", shade[int(status)], size=7)


def _boxes(ax, scan: Scan, table: np.ndarray) -> None:
    """The box of every cluster seen from above, and its number."""
    from matplotlib.patches import Rectangle
    for oid, cells, cx, cy, cz, x0, y0, z0, x1, y1, z1, nearest in scan.clusters:
        colour = table[int(oid)]
        ax.add_patch(Rectangle((y0, x0), y1 - y0, x1 - x0, fill=False, edgecolor=colour, linewidth=1.0, alpha=0.9))
        _label(ax, cy, cx, f"{int(oid)}", "black", size=7)


def _risk_areas(ax, scan: Scan) -> None:
    """The risk area of every confirmed track: where it may be in the coming seconds."""
    from matplotlib.patches import Polygon
    if scan.risk_areas is None:
        return
    for row in scan.risk_areas:
        corners = outline(row[1:5], row[5:9])
        ax.add_patch(Polygon(corners[:, ::-1], closed=True, facecolor=RISK_COLOUR + (0.12,), edgecolor=RISK_COLOUR + (0.6,), linewidth=1.0, zorder=3))


def _risk_boxes(ax, scan: Scan) -> None:
    """The box now and the box at the end of every risk area, plain (dashed) and grown (solid)."""
    from matplotlib.patches import Rectangle
    if scan.risk_areas is None:
        return
    for row in scan.risk_areas:
        for box, colour, style in ((row[9:13], START_COLOUR, "--"), (row[13:17], END_COLOUR, "--"), (row[1:5], START_COLOUR, "-"), (row[5:9], END_COLOUR, "-")):
            ax.add_patch(Rectangle((box[1], box[0]), box[3] - box[1], box[2] - box[0], fill=False, edgecolor=colour, linestyle=style, linewidth=1.0, zorder=4))


def _collisions(ax, scan: Scan) -> None:
    """The risk areas that lead to a collision, in red, with the seconds until the first contact."""
    from matplotlib.patches import Polygon
    if scan.collisions is None or scan.risk_areas is None:
        return
    areas = {int(r[0]): r for r in scan.risk_areas}
    messages = {int(r[0]): r for r in scan.responses} if scan.responses is not None else {}
    for tid, enter, leave, distance in scan.collisions:
        row = areas[int(tid)]
        message = messages.get(int(tid))
        text = f"{enter:.1f} s" if message is None else (f"{enter:.1f} s, ACTIVE {message[4]:.1f} m/s2" if message[2] else f"{enter:.1f} s, {int(message[1])} fr")
        ax.add_patch(Polygon(outline(row[1:5], row[5:9])[:, ::-1], closed=True, facecolor=COLLISION_COLOUR + (0.25,), edgecolor=COLLISION_COLOUR, linewidth=1.8, zorder=5))
        _label(ax, (row[2] + row[4]) / 2.0, (row[1] + row[3]) / 2.0 + 1.0, text, COLLISION_COLOUR, size=8)


def _tracks(ax, scan: Scan) -> None:
    """Every track as a ring (or a cross when no cluster matched it), its number, and for a speed that is known an arrow.
    An arrow that runs past the edge of the picture is cut off there."""
    from matplotlib.patches import FancyArrowPatch
    if scan.tracks is None:
        return
    for tid, x, y, vx, vy, confirmed, static, misses, kind, extent, sigma in scan.tracks:
        speed = float(np.hypot(vx, vy))
        state = track_state(confirmed, static, speed, sigma)
        colour = STATE_COLOURS[state]
        ax.plot([y], [x], marker="x" if misses > 0 else "o", markersize=10, markerfacecolor="none", markeredgecolor=colour,
                markeredgewidth=1.6, linestyle="none", zorder=6)
        text = f"T{int(tid)}" + (f" {speed:.1f}" if state in ("moving", "slow") else ("?" if state == "unknown" else ""))
        _label(ax, y - 0.5, x, text, colour, size=7.5)
        if state == "moving":
            ax.add_patch(FancyArrowPatch((y, x), (y + ARROW_SECONDS * vy, x + ARROW_SECONDS * vx), arrowstyle="-|>", mutation_scale=10,
                                         color=colour, lw=1.8, zorder=6))


def _notes(ax, scan: Scan) -> None:
    """The legend (the track states, then the boxes and the risk area beside them), and two lists as text, each in two columns: the tracks and the objects in view."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.axis("off")
    handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", markeredgecolor=STATE_COLOURS[s], markersize=9,
                      markeredgewidth=1.6, label=text) for s, text in STATE_TEXT.items()]
    handles.append(Line2D([], [], marker="x", linestyle="none", color="black", markersize=8, label="no cluster matched it this frame"))
    handles += [Line2D([], [], color=c, linestyle=s, label=f"{n} box, {k}") for n, c in (("start", START_COLOUR), ("end", END_COLOUR)) for k, s in (("plain", "--"), ("grown", "-"))]
    handles.append(Patch(facecolor=RISK_COLOUR + (0.12,), edgecolor=RISK_COLOUR + (0.6,), label="risk area (known speed)"))
    handles.append(Patch(facecolor=COLLISION_COLOUR + (0.25,), edgecolor=COLLISION_COLOUR, label="collision course: time, frames or ACTIVE"))
    ax.legend(handles=handles, ncol=2, loc="upper left", frameon=False, fontsize=7.5, columnspacing=1.2, title=f"tracks (T): ring colour = state, arrow = {ARROW_SECONDS:g} s of motion", title_fontsize=8)
    lists = []
    if scan.tracks is not None:
        x, y = scan.tracks[:, 1], scan.tracks[:, 2]
        in_view = scan.tracks[(x >= VIEW_FORWARD[0]) & (x <= VIEW_FORWARD[1]) & (np.abs(y) <= VIEW_LATERAL[0])]
        items = []
        for r in in_view[np.argsort(in_view[:, 0])]:
            speed = float(np.hypot(r[3], r[4]))
            items.append(f"T{int(r[0]):<4d} {track_state(r[5], r[6], speed, r[10]):<8s} {r[1]:5.1f} m   {speed:4.1f} +- {r[10]:.1f}")
        lists.append(([f"{len(in_view)} tracks in view, by id:", "id, state, ahead, speed +- uncertainty (m/s)"], items))
    if scan.clusters is not None and len(scan.clusters):
        x, y = scan.clusters[:, 2], scan.clusters[:, 3]
        in_view = scan.clusters[(x >= VIEW_FORWARD[0]) & (x <= VIEW_FORWARD[1]) & (np.abs(y) <= VIEW_LATERAL[0])]
        items = [f"{int(r[0]):<4d} {int(r[1]):5d} cells  {r[8] - r[5]:.1f}x{r[9] - r[6]:.1f}x{r[10] - r[7]:.1f}   {r[11]:.1f} m"
                 for r in in_view[np.argsort(in_view[:, 0])].tolist()]
        lists.append(([f"{len(in_view)} objects in view, by number:", "number, cells, size (m), distance"], items))
    row = 2
    for heading, items in lists:
        half = (len(items) + 1) // 2
        _text(ax, 0.0, row, heading)
        _text(ax, 0.0, row + len(heading), items[:half])
        _text(ax, 0.5, row + len(heading), items[half:])
        row += len(heading) + half + 3


def _text(ax, left: float, row: int, lines: list[str]) -> None:
    """Lines of text, `row` lines below the top of the panel, `left` of the way across it."""
    ax.annotate("\n".join(lines), (left, 0.78), xycoords="axes fraction", xytext=(0, -row * NOTE_POINTS * 1.2), textcoords="offset points",
                family="monospace", fontsize=NOTE_POINTS, va="top")


def _label_legend(fig) -> None:
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=COLOURS[k], label=LABEL_NAMES[k]) for k in (GROUND, OTHER, BUILDING, NONE)],
               loc="lower center", ncol=4, frameon=False, fontsize=9)


def _label(ax, x, y, text: str, colour, size: float = 8) -> None:
    """Text with a white outline, so it can be read over points. It is cut off at the edge of the picture."""
    import matplotlib.patheffects as effects
    ax.text(x, y, text, fontsize=size, color=colour, fontweight="bold", clip_on=True, zorder=7,
            path_effects=[effects.withStroke(linewidth=2.4, foreground="white")])