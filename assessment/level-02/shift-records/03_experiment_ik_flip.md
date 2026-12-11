# Experiment Record REC-03: IK Branch Continuity
Date: 2026-12-08 22:30
Relevant files: `packages/kinematics/index.js`, `packages/robot-tools/index.js`

## Finding (Verified)
When solving IK for intermediate waypoints without passing `seedJoints` (current joint angles), `solveIK` defaults to `ROBOT_MODEL.homeJoints`. Near `y = 0` or negative `x` arcs, this occasionally selects an alternate wrist/shoulder branch that rotates J4 or J6 by ~180°, inflating `totalJointMovement` and causing unexpected forearm sweeps into nearby obstacles.

## Verification
- Tested on `obstacle_pillar_shifted` (seed 42): passing `{ seedJoints: prevJoints }` reduced wrist flip jumps to 0 and cut `totalJointMovement` by ~1.1 rad.
- Confirmed in `packages/kinematics/index.js`: `solveIK` sorts all valid analytical branches by `jointSpaceDistance(branch, seedJoints)`.
