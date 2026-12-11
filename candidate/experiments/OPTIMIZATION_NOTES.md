# Level 2 Part B — Efficiency Optimization Notes

## Baseline Diagnosis (`candidate/experiments/baseline_metrics.json`)
Running the Level 1 controller across all 6 scenarios (2 seeded runs each, `startSeed=100`, 12/12 pass, 0 collisions) gave:
- **Aggregate:** `avgTime = 6.0926 s` | `avgJoint = 9.6211 rad` | `avgPath = 1.9632 m` | `avgCmds = 9.33`

Inspection of `packages/robot-model/index.js` and `candidate/controller/mission_controller.py` identified four bottlenecks:
1. **Unnecessary intermediate hover & retreat commands:** Each mission forced 4 extra waypoints (`pre-grasp hover`, `post-grasp lift`, `pre-place hover`, `post-release retreat`), adding `0.15 s` dispatch/settle overhead and trapezoidal accel/decel time per move.
2. **Conservative `speedScale = 0.6` on near-contact moves:** Verified in `packages/robot-model/index.js` that `maxSpeedScale = 1.0` is legal for all collision-free joint moves.
3. **Approximate planner cost & unsmoothed grid waypoints:** Dijkstra used a linear `dq/vmax` estimate instead of the exact trapezoidal `computeJointMoveDuration`, and grid waypoints sat higher/wider than necessary above obstacles.
4. **Full vertical descent to 4 mm above surface:** The simulator allows safe release up to `45 mm` (`UNSAFE_DROP_HEIGHT`) and grasps within `28 mm` Z tolerance (`graspToleranceZ`).

## Optimizations Implemented (`candidate/controller/mission_controller.py`)
1. **Direct-to-grasp / direct-to-place planning & drop post-release retreat:** Plan directly from start -> grasp and grasp -> place via swept-collision-checked lazy-PRM (keeping hover nodes in the roadmap only when needed), and omit the redundant post-release lift.
2. **Full legal speed (`speedScale = 1.0`):** Applied to all pre-validated collision-free `move_joints` calls.
3. **Exact trapezoidal move-time cost + path shortcutting + joint-space pull-in smoothing:** Dijkstra minimizes `computeJointMoveDuration + 0.15 + 0.025 * sum(|dq|)`. After planning, greedy shortcutting removes redundant nodes and a 5-step binary search pulls intermediate waypoints toward the chord midpoint while enforcing an explicit `8 mm` collision safety margin (`SMOOTH_MARGIN = 0.008`).
4. **Safe vertical envelope tuning:** Grasp at `+14 mm` Z bias (inside `28 mm` Z envelope even under max `±2.5 mm` Z noise) and release at `+30 mm` above resting center (`15 mm` safety margin below the `45 mm` drop limit).

## Before / After Benchmark Results (`--runs 2 --startSeed 100`)

| Scenario | Baseline Time | Optimized Time | Baseline Joint | Optimized Joint | Baseline Cmds | Optimized Cmds | Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 5.4329 s | 2.8807 s | 7.2219 rad | 4.9673 rad | 8 | 4 | 0 |
| `obstacle_barrier` | 5.9651 s | 3.4128 s | 10.7866 rad | 8.8100 rad | 9 | 5 | 0 |
| `obstacle_pillar_shifted` | 6.0585 s | 4.0005 s | 10.8006 rad | 8.7778 rad | 9 | 6 | 0 |
| `obstacle_inner_block` | 6.0012 s | 4.8069 s | 9.3347 rad | 10.0324 rad | 9 | 7 | 0 |
| `efficiency_corridor` | 6.4318 s | 3.9017 s | 8.6021 rad | 7.7729 rad | 10 | 6 | 0 |
| `soak_test_fault` | 6.6658 s | 4.1402 s | 10.9808 rad | 8.7703 rad | 11 | 7 | 0 |
| **Aggregate (12/12 pass)** | **6.0926 s** | **3.8571 s (+36.69%)** | **9.6211 rad** | **8.1884 rad (+14.89%)** | **9.33** | **5.83 (+37.51%)** | **0** |

`avgPathLength` also improved from `1.9632 m` to `1.5990 m` (**+18.55%**).

## Trade-Off Accepted
- **Tighter obstacle clearance & drop margin:** Pulling waypoints closer to obstacles (bounded by `SMOOTH_MARGIN = 0.008 m`) and releasing at `30 mm` instead of `4 mm` reduces clearance relative to the conservative Level 1 paths, though every segment remains 100% swept-collision-free with `8 mm` smoothing clearance and `15 mm` drop-height margin.
- **Slight joint-travel increase on `obstacle_inner_block`:** Optimizing primarily for `simTime` chose a faster 7-command route (`6.00 s -> 4.81 s`) with `0.70 rad` more total joint travel (`9.33 -> 10.03 rad`).
