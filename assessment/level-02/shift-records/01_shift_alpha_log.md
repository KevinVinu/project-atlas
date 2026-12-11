# Shift Alpha Handover Notes (2026-12-08 18:40)
Author: Engineer R. Patel

## Observations on ATLAS-6R
- Confirmed from `packages/robot-model/index.js`: tool offset `dTool = 0.14 m` from wrist center to TCP.
- Energy module `EM-01` height is `0.08 m`. Because collision checks include the carried module OBB (`packages/collision-engine/index.js`), TCP must clear obstacle tops by at least `0.04 m` (half module height) plus safety margin, not just gripper clearance.
- Observed that `baffle_main` top height is `0.28 m`, so lifting TCP to `z = 0.36 m` is always enough to fly over any central barrier.
- Gripper release height: releasing `EM-01` more than `45 mm` above the destination surface triggers `UNSAFE_DROP_HEIGHT` (`packages/simulation-engine/index.js`). Always descend to resting height before calling `openGripper()`.

## Open Item
- Had not tested with rotated modules or station shifts yet. Passing to Shift Beta.
