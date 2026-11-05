from dataclasses import dataclass


@dataclass(frozen=True)
class GroundConfig:
    noise_tol_m: float        # a point this close to the predicted ground height is ground (range noise, small bumps)
    slope_error_deg: float    # how wrong the slope estimate may be at the start of a ray, before any ground is seen
    curvature: float          # 1/m, how fast the ground may bend up or down (adds 0.5 * curvature * gap^2 to the tolerance)
    start_tol_m: float        # the first ground point of a ray may be this far from the plane of the car's wheels
    curb_height_m: float      # a step up of at most this much, followed by ground at the new height, is a curb
    curb_reach_m: float       # a curb step is only recognised between two returns at most this far apart (horizontally)
    close_reach_m: float      # between two returns at most this far apart, a gentle slope is ground (a kink in the road)
    close_slope_deg: float    # "gentle" = at most this steep
    slope_max_deg: float      # steepest slope the estimate may follow
    slope_memory_m: float     # the slope estimate averages over about this much ground
    behind_tol_m: float       # a ground point may be this much nearer than the last ground point
    min_move_m: float         # the slope estimate is only updated by points at least this far beyond the last ground point
    row_window: int           # columns to each side used to compare a ground point with its neighbours in the same row
    row_percentile: int       # the neighbours are compared at this percentile of their height error
    row_outlier_m: float      # a ground point this far above its neighbours in the row is not ground
    foot_slope_deg: float     # a ground cell right under an "other" cell, on a line at least this steep, is part of the object