# Open problems

Things we decided to leave for later. We review this list at every stage gate.

## Communication and car
- The build is much slower than the editor. The lidar scan takes 40 ms instead of 4.4 ms. The camera takes about 28 ms instead of 14 ms. We do not know why. We test in the editor. At the end we fix this and measure again in the build.
- The car stays stopped while any message exists. This is the first version. We change it later if needed.
- The odometer is sent in every bundle. You will read the code and decide if it stays.
- Run a full performance check once the risk stage exists. The `wire` hop has a tail of about 11 ms at the 97th percentile. Compare raw and JPEG camera frames.

## Messages
- A message can only move its stop position closer, never further away. We keep this for now.
- A message is removed when its object disappears from view. A person behind a parked car could still step out. We solve this in the risk stage.

## Identification and tracking
- The ground must be detected properly. Far away, the lidar hits the ground in only a few places. We must solve this, not accept it.
- The tracker gives a speed to things that do not move, such as the kerb, the sidewalk and the scenery. This must be fixed.
- Culling means spending less time on objects that cannot reach the car in time. It is decided from limits (maximum speed and acceleration), never from a predicted speed. It is never permanent. It may not be needed, so we measure first.
- Try camera methods alone and together with the lidar.
- Change the lidar position, direction and resolution only as a last resort.
- Measure three things: objects split into pieces, objects seen only in part, and ID switches.
- Small pieces of walls, cut off by trees, lamp posts or lower buildings, get a false speed, mostly along the road. The cut edge slides along the wall as the car drives. Changes to how the measurement is weighted did not remove it, and dropping high pieces is too risky. The risk stage must check the path corridor and the direction of the speed uncertainty, not only the speed.
- A track can sit far from any object. Clusters joined to a track (`attach`) are measured as one object, with its middle between them. Look at this if it causes trouble in the risk stage.
- An approaching object needs about 0.6 s to get a known speed, and its speed is about 10% too low. Until then it is marked unknown, never static. The risk stage must treat an unknown speed as possibly fast.

## Process
- Write the README and the design notes after things work.
- Delete the throwaway `camera_tail.py` and `server/reports/stage_report.py`.
- Fix old text: `--run-dir` should be `--name` in `docs/scenarios.md`, and `testing/requirements.txt` in `docs/environment.md`.
- Remove `numba` and `llvmlite` from `server/requirements.txt` (unused) and add `matplotlib`.