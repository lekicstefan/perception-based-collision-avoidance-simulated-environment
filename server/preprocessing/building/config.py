from dataclasses import dataclass


@dataclass(frozen=True)
class BuildingConfig:
    line_tol_m: float        # cells of one column form a vertical line if their horizontal distances from the sensor are within this
    line_min_points: int     # a vertical line needs at least this many cells
    link_gap_m: float        # two vertical lines in neighbouring columns can be linked, and two perpendicular surfaces make a corner, if they are at most this far apart (seen from above)
    flat_tol_m: float        # a line joins a surface only if it is within this of the straight line through the lines the surface has so far
    min_area_m2: float       # a surface (connected vertical lines) of at least this area is a building (this much or more)
    corner_angle_tol_deg: float   # two surfaces meet at a corner if they are perpendicular, give or take this
    corner_min_lines: int    # a surface needs at least this many vertical lines to take part in a corner or a bridge
    bridge_gap_m: float      # two parts of one straight wall, cut apart by something in front of it, are one wall if they are at most this far apart along it
    side_offset_m: float     # a building group whose centre is at least this far sideways from the centre of the car is a left or right one
    remove_by_ground: bool   # switch for the last step: left and right buildings with ground beside them lose their label