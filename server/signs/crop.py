import numpy as np
from PIL import Image

from server.geometry.calibration import Calibration


def crop_box(calibration: Calibration, row: list, z_low: float, z_high: float, width: int, height: int) -> tuple[int, int, int, int] | None:
    """crop_box_of for a cluster card of the reports: number, cells, centre, the two corners of the box, distance."""
    return crop_box_of(calibration, row[5:8], row[8:11], z_low, z_high, width, height)


def crop_box_of(calibration: Calibration, box_min, box_max, z_low: float, z_high: float, width: int, height: int) -> tuple[int, int, int, int] | None:
    """The pixels around the box of a cluster, from z_low to z_high above the ground, a little wider. None if it is not in the camera picture."""
    corners = np.array([[x, y, z] for x in (box_min[0], box_max[0]) for y in (box_min[1], box_max[1]) for z in (z_low, z_high)])
    u, v, depth = calibration.camera.project(corners)
    if np.any(depth < 0.5):
        return None
    pad = 0.1 * max(u.max() - u.min(), v.max() - v.min()) + 2.0
    x0, x1 = max(int(np.floor(u.min() - pad)), 0), min(int(np.ceil(u.max() + pad)), width)
    y0, y1 = max(int(np.floor(v.min() - pad)), 0), min(int(np.ceil(v.max() + pad)), height)
    return (x0, y0, x1, y1) if x1 - x0 >= 4 and y1 - y0 >= 4 else None


def projected_box(calibration: Calibration, box_min, box_max, z_low: float, z_high: float) -> tuple[float, float, float, float] | None:
    """The box of a cluster, from z_low to z_high above the ground, as it appears in the camera picture: u0, v0, u1, v1. None if part of it is behind the camera."""
    corners = np.array([[x, y, z] for x in (box_min[0], box_max[0]) for y in (box_min[1], box_max[1]) for z in (z_low, z_high)])
    u, v, depth = calibration.camera.project(corners)
    if np.any(depth < 0.5):
        return None
    return float(u.min()), float(v.min()), float(u.max()), float(v.max())


def square_window(box: tuple[int, int, int, int]) -> tuple[int, int, int]:
    """left, top and side of the square around the middle of the box, as wide as its longer side. It may reach outside the picture."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    return int(round((x0 + x1) / 2.0 - side / 2.0)), int(round((y0 + y1) / 2.0 - side / 2.0)), side


def square_crop(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """The square of the camera picture around the middle of the box, as wide as its longer side. What lies outside the picture repeats its edge."""
    left, top, side = square_window(box)
    height, width = rgb.shape[:2]
    part = rgb[max(top, 0):min(top + side, height), max(left, 0):min(left + side, width)]
    pad = ((max(-top, 0), max(top + side - height, 0)), (max(-left, 0), max(left + side - width, 0)), (0, 0))
    return np.pad(part, pad, mode="edge")


def resize(rgb: np.ndarray, px: int) -> np.ndarray:
    return np.asarray(Image.fromarray(rgb).resize((px, px), Image.Resampling.BILINEAR))