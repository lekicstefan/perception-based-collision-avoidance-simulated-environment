NOT_OTHER, TOO_HIGH, TOO_LOW, BEHIND, STEP_TOO_FAR, SECOND_STEP, CURB_REJECTED, ROW_OUTLIER, FOOT = range(9)    # why a cell is OTHER (debugging only)
REASON_NAMES = ["-", "above the predicted ground", "below the predicted ground", "nearer than the last ground point",
                "small step but the last ground point is too far", "second step in a row", "curb step not confirmed by the next point",
                "sticks out from its neighbours in the row", "lowest cell under an object, on its vertical face"]