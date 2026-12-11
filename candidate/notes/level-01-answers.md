# Level 1 — Engineering Answers

**1. Language & Routing Approach**
Python (`candidate/controller/mission_controller.py`, stdlib + `sdk/python/atlas_client.py`; config `mode: "command"`). Every motion is a `move_joints` between IK configurations whose swept segment has already passed `check_collision`. If the direct transfer segment is blocked, a lazy-PRM generates top-down waypoints on a polar grid derived from the live source/destination bearings (5 bearings × 5 radii × 5 heights, plus points straight above each station). It keeps up to 2 collision-free IK branches per point and runs Dijkstra on the complete graph, with estimated move time (slowest joint plus 0.15 s overhead) as the edge cost. Only edges on the current best path are swept-checked; any blocked edge is removed and the search reruns. The same code goes over the barrier, around the 0.88 m column, and outside the inner rack. All geometry comes from `scan_environment()` / `get_object_pose()`; no scenario coordinates are hardcoded.

**2. Physical Limits & Swept Collisions**
The rule that mattered most: a failed `moveToPose`/`moveJoints` (an IK failure or a halted collision) still counts as a constraint violation or collision. So nothing can be "tried" on the live robot. Every segment is validated first with `check_collision({fromJoints, toJoints})`, which includes the carried 70×70×80 mm box. After the grasp the edge cache is cleared, so transfer edges are re-checked with the box attached. The other key rule was safe release: the module is lowered until its centre is 4 mm above resting height (`surfaceZ + 0.04`), well inside the 45 mm drop limit. It is clear of the platform solid, and the simulator then snaps it to the surface, so dZ = 0.

**3. Fault & Uncertainty Recovery**
Each `close_gripper()` is confirmed with `inspect_gripper().holdingObjectId`. On `GRIPPER_SLIP_FAULT` the controller calls `open_gripper()` and re-reads the pose. The module is still inside the capture envelope, so it retries in place, which saves two moves (soak run: 8.21 s → 6.68 s). On an empty grasp it backs off to the hover pose and re-approaches. Retries are capped at 4 attempts. For noise: the ±10 mm per-seed offset is well inside the 32 mm capture radius, so the module is grasped at its measured pose. Once held, `get_object_pose` returns the noise-free pose, so the true TCP→module offset is measured and subtracted from the place target. It is rotated if the jaw yaw changes, so no XY bias reaches Station B (soak placement error 0.0 mm).

**4. Custom Scenario & Verification**
`candidate/experiments/custom_twin_columns.json` contains:
- a 0.90 m outer column, an angled mid wall and an inner guard;
- asymmetric shifted stations and a module rotated −0.7 rad;
- ±10 mm noise and two consecutive slips.

It passes with seeds 42 and 7 (`npm run sim -- --scenario candidate/experiments/custom_twin_columns.json --seed 42`).

Layouts that could still break the controller:
- passages that only fit off the polar grid, such as narrow slots or tunnels needing a non-top-down wrist;
- an obstacle whose only route is behind the base;
- a station with no collision-free vertical approach.

One detail I checked in the code myself: my first draft of the custom scenario failed. A debug script against `SimulationEngine` showed that every grasp IK branch hit the inner guard with `upper_arm`, so the layout was physically impossible, not a controller bug. I also read `packages/simulation-engine` myself to confirm that failed moves increment the violation counters, and that sensor noise is a fixed per-seed offset removed while the module is held.
