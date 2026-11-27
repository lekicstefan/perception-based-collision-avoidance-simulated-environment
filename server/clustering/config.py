from dataclasses import dataclass


@dataclass(frozen=True)
class ClusteringConfig:
    beta_deg: float          # two neighbouring cells are linked if the angle at the farther one, between its line of sight and the line to the other cell, is at least this (a jump in distance gives a small angle)
    gap_cap_m: float         # and if they are not further apart than this ...
    gap_pitch_factor: float  # ... or than this many cell spacings at that distance, whichever is more, so far surfaces with sparse cells stay whole
    weak_beta_deg: float     # a link with an angle between this and beta_deg is kept if the cells lie on a straight line seen from above (a surface seen almost edge-on); a jump in distance does not
    collinear_tol_m: float   # how far a cell may be off the line through its two neighbours, seen from above, and still count as on a straight line
    bridge_columns: int      # cells up to this many columns apart in a row are linked across something nearer that hides the gap between them (a tree behind a pole)
    merge_margin_m: float    # clusters whose boxes touch or overlap, give or take this, are one object (the pieces of a tree or a car)
    min_extent_m: float      # a cluster whose points span less than this (the diagonal of its box) is dropped