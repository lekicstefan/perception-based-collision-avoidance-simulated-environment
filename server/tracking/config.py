from dataclasses import dataclass


@dataclass(frozen=True)
class TrackingConfig:
    accel_sigma_mps2: float          # how much an object may speed up or slow down between frames: the filter's trust in a constant velocity
    sigma_both_edges_m: float        # noise of the measured position when both edges of the object are real (seen, not cut by something nearer)
    sigma_one_edge_m: float          # ... when only one edge is real
    sigma_no_edge_m: float           # ... when none is, then the nearest point stands in for the middle: this is how far off it may be at a right angle to the visible surface
    no_edge_across_fraction: float   # ... and along the visible surface (the line between its edges) it may be off by this share of the visible width (the nearest point of a wall slides along it as the car drives)
    sigma_per_range_m: float         # added to each of those, per metre of distance to the object
    initial_speed_sigma_mps: float   # how little a new track knows about its speed
    edge_see_through_m: float        # the cell beside an edge counts as seen past the object if it is empty or farther than the edge by more than this
    edge_real_fraction: float        # an edge is real if at least this share of its cells see past the object
    gate_chi2: float                 # a cluster can only match a track if its squared distance to the prediction, in units of the uncertainty, is below this
    attach_margin_m: float           # a left-over cluster this close to the extent of a track that lost part of itself joins that track
    attach_fraction: float           # a track lost part of itself if its matched cluster spans less than this share of the extent it had
    min_extent_m: float              # the smallest extent a track remembers
    confirm_hits: int                # frames with a match before a track counts as confirmed
    max_misses: int                  # frames in a row without a match before a confirmed track ends
    max_misses_tentative: int        # the same for a track that is not confirmed yet
    static_max_speed_mps: float      # a track can only be static while its speed is below this ...
    static_max_sigma_mps: float      # ... and its speed is known better than this
    static_confirm_frames: int       # ... for this many matched frames in a row; one frame that fails ends it
    merge_frames: int                # a track that finds no cluster but sits inside another track and moves with it for this many frames is dropped
    merge_speed_mps: float           # "moves with it" means its velocity differs by less than this