# Open Handover Scratchpad (REC-07)

Things still unclear / pending for Shift Gamma:
1. Does `candidate/controller/missionController.js` currently detect `GRIPPER_SLIP_FAULT` (via `closeGripper().ok` / `inspectGripper().data.holdingObjectId`) and retry (`openGripper()` -> `closeGripper()`)? Needs verification & implementation!
2. When `sensorNoise.enabled === true`, if the robot grasps an object with a 10 mm horizontal offset (`localOffset`), does placing the TCP at `destination.position` still land inside `destination.tolerance = 0.025 m`? (Check: 10 mm offset <= 25 mm tolerance, so yes IF controller doesn't add extra XY error! Still worth testing across multiple seeds.)
3. What if an unseen scenario combines:
   - Raised obstacle(s),
   - Shifted source & destination stations,
   - Bounded sensor noise, AND
   - First-attempt `GRIPPER_SLIP_FAULT`?
   Controller must handle ALL FOUR simultaneously without hardcoding scenario parameters.
