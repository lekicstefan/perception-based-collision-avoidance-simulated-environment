from __future__ import annotations

import numpy as np
from scipy.ndimage import percentile_filter

from server.input.lidar_geometry import LidarGeometry
from server.input.range_image import RangeImage
from server.preprocessing.ground.column_state import ColumnState, Verdict
from server.preprocessing.ground.config import GroundConfig
from server.preprocessing.ground.reasons import BEHIND, CURB_REJECTED, FOOT, ROW_OUTLIER, SECOND_STEP, STEP_TOO_FAR, TOO_HIGH, TOO_LOW
from server.preprocessing.labels import GROUND, OTHER


class GroundRemover:
    def __init__(self, geometry: LidarGeometry, config: GroundConfig):
        self.geometry = geometry
        self.config = config
        dirs = geometry.dirs_vehicle
        self.hdir = np.hypot(dirs[..., 0], dirs[..., 1])      # horizontal distance per metre of range
        self.vdir = dirs[..., 2]
        self.sensor_z = float(geometry.origin[2])             # height of the sensor above the plane of the car's wheels
        self.reasons = np.zeros((geometry.rows, geometry.cols), dtype=np.uint8)   # of the last classify call
        self.tan_max = np.tan(np.radians(config.slope_max_deg))
        self.tan_err = np.tan(np.radians(config.slope_error_deg))
        self.tan_close = np.tan(np.radians(config.close_slope_deg))
        self.tan_foot = np.tan(np.radians(config.foot_slope_deg))

    def classify(self, img: RangeImage) -> np.ndarray:
        """Label of every cell (NONE, GROUND, OTHER), shape (rows, cols).

        Every column of the range image is one ray direction seen from above, so it is followed from the lowest beam up
        as a profile of horizontal distance d and height z. Ground is what continues the ground seen so far."""
        valid = img.valid
        d, z = self._profile(img)
        label = np.zeros(valid.shape, dtype=np.uint8)
        reason = np.zeros(valid.shape, dtype=np.uint8)
        self._follow_columns(valid, d, z, label, reason)
        self._give_feet_to_objects(valid, d, z, label, reason)
        self.reasons = reason
        return label

    def _profile(self, img: RangeImage) -> tuple[np.ndarray, np.ndarray]:
        """Horizontal distance d and height z of every cell."""
        r = np.where(img.valid, img.range_m, 0.0).astype(np.float64)
        return r * self.hdir, self.sensor_z + r * self.vdir

    def _follow_columns(self, valid, d, z, label, reason) -> None:
        column = ColumnState(valid.shape[1])
        for i in range(valid.shape[0] - 1, -1, -1):
            if valid[i].any():
                self._label_row(i, valid[i], d[i], z[i], column, label, reason)

    def _label_row(self, i, v, di, zi, column: ColumnState, label, reason) -> None:
        c = self.config
        verdict = self._judge(di, zi, column)
        verdict = self._take_back_failed_steps(v, di, zi, column, verdict, label, reason)
        column.pending &= ~v
        ok = v & verdict.fits
        small = v & verdict.ahead & ~ok & (verdict.error > 0) & (verdict.error <= c.curb_height_m)
        step = small & (verdict.delta <= c.curb_reach_m) & ~column.stepped
        reason[i] = self._why_not_ground(v, ok, step, small, verdict, column.stepped)
        ok = self._drop_row_outliers(zi, ok, reason[i])
        label[i][v] = OTHER
        label[i][ok | step] = GROUND
        self._advance(i, di, zi, verdict.delta, ok, step, column)

    def _judge(self, di, zi, column: ColumnState) -> Verdict:
        c = self.config
        delta = np.maximum(di - column.dist, 0.0)
        near = (delta <= c.close_reach_m) & (np.abs(zi - column.height) <= self.tan_close * delta + c.noise_tol_m)
        error = zi - (column.height + column.slope * delta)
        uncertainty = np.where(column.known, self.tan_err * c.slope_memory_m / (c.slope_memory_m + column.dist), self.tan_err)
        tolerance = c.noise_tol_m + uncertainty * delta + 0.5 * c.curvature * delta * delta
        tolerance = np.where(column.dist > 0, tolerance, np.maximum(tolerance, c.start_tol_m))
        return Verdict(delta, error, tolerance, di >= column.dist - c.behind_tol_m, near)

    def _take_back_failed_steps(self, v, di, zi, column: ColumnState, verdict: Verdict, label, reason) -> Verdict:
        """A curb step counts only if the ground goes on at the new height: a point that does not fit takes the step back."""
        bad = column.pending & v & ~verdict.fits
        if not bad.any():
            return verdict
        columns = np.flatnonzero(bad)
        label[column.pending_row[columns], columns] = OTHER
        reason[column.pending_row[columns], columns] = CURB_REJECTED
        column.rewind(bad)
        return self._judge(di, zi, column)

    def _why_not_ground(self, v, ok, step, small, verdict: Verdict, stepped) -> np.ndarray:
        """Reason code of every valid cell that is neither ground nor a curb step, 0 for the others."""
        step_reason = np.where(stepped, SECOND_STEP, STEP_TOO_FAR)
        height_reason = np.where(verdict.error > 0, TOO_HIGH, TOO_LOW)
        reason = np.where(~verdict.ahead, BEHIND, np.where(small, step_reason, height_reason))
        return np.where(v & ~ok & ~step, reason, 0)

    def _drop_row_outliers(self, zi, ok, reason_row) -> np.ndarray:
        """A ground point that stands out from the ground points beside it in the same row is not ground."""
        c = self.config
        if ok.sum() <= 2 * c.row_window:
            return ok
        fill = np.where(ok, zi, np.inf)
        low = percentile_filter(fill, c.row_percentile, size=2 * c.row_window + 1, mode="constant", cval=np.inf)
        outlier = ok & (zi - low > c.row_outlier_m)
        reason_row[outlier] = ROW_OUTLIER
        return ok & ~outlier

    def _advance(self, row, di, zi, delta, ok, step, column: ColumnState) -> None:
        """Move the last ground point and the slope estimate of every column on to the cells just taken."""
        c = self.config
        moved = ok & (delta > c.min_move_m)
        seg = (zi - column.height) / np.maximum(delta, 1e-6)
        gain = delta / (delta + c.slope_memory_m)
        new = np.where(column.known, column.slope + gain * (seg - column.slope), seg)
        column.mark_pending(step, row)
        column.slope = np.where(moved, np.clip(new, -self.tan_max, self.tan_max), column.slope)
        column.known |= moved
        take = ok | step
        column.dist = np.where(take, di, column.dist)
        column.height = np.where(take, zi, column.height)
        column.stepped = np.where(step, True, np.where(ok, False, column.stepped))

    def _give_feet_to_objects(self, valid, d, z, label, reason) -> None:
        """The lowest cell that hits an object looks like gentle ground from the cell below it, but the cell above it is
        on a near-vertical line with it, so walking down each column such a cell is given to the object."""
        c = self.config
        cols = valid.shape[1]
        above_d, above_z, above_other = np.zeros(cols), np.zeros(cols), np.zeros(cols, dtype=bool)
        for i in range(valid.shape[0]):
            v = valid[i]
            rise = above_z - z[i]
            foot = v & (label[i] == GROUND) & above_other & (rise > c.noise_tol_m) & (rise >= self.tan_foot * np.abs(above_d - d[i]))
            label[i][foot] = OTHER
            reason[i][foot] = FOOT
            above_d, above_z, above_other = np.where(v, d[i], above_d), np.where(v, z[i], above_z), np.where(v, label[i] == OTHER, above_other)