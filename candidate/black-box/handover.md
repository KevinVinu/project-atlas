# ATLAS-6R Shift Handover — Engineering Black Box

**Workcell:** ATLAS-6R Cell 04  
**Persistent Store:** `candidate/black-box/handover.json` (queried via `candidate/black-box/store.js` or `python candidate/black-box/black_box.py summary`)  
**Active Controller:** `candidate/controller/mission_controller.py` (`mode: "command"` in `candidate/atlas.config.json`)

---

## 1. Verified Ground Truth & Physical Limits

| ID | Verified Fact | Source / Citation |
|---|---|---|
| **BB-001** | `dTool = 0.14 m` (wrist to TCP); `EM-01` height is `0.08 m`. Swept collision checks include the carried module OBB, so TCP must clear obstacle tops by `>= 0.04 m` plus margin. | `01_shift_alpha_log.md`, `packages/robot-model/index.js`, `packages/collision-engine/index.js` |
| **BB-002** | Releasing `EM-01` more than `0.045 m` (`45 mm`) above the supporting surface triggers `UNSAFE_DROP_HEIGHT` and increments `constraintViolationCount`. | `01_shift_alpha_log.md`, `packages/simulation-engine/index.js` |
| **BB-003** | Valid `speedScale` range is **`[0.05, 1.0]`** (default `0.7`). Commands at `speedScale = 1.0` are fully legal; only values `> 1.0` fail with `SPEED_LIMIT_EXCEEDED`. | `REC-02`, `packages/robot-model/index.js`, `packages/simulation-engine/index.js` |
| **BB-004** | Always pass `{ seedJoints: currentJoints }` to `solveIK`. Omitting it defaults to `homeJoints` and causes ~180° J4/J6 wrist flips and unnecessary forearm sweeps (~1.1 rad extra travel). | `REC-03`, `03_experiment_ik_flip.md`, `packages/kinematics/index.js` |
| **BB-005** | **MC-412 Workcell Changes:** Central barrier upgraded from `0.28 m` to `0.42 m`; Processing Station B shifted `+40 mm` in `+Y`; bounded sensor noise is active on unheld scans (`<= 10 mm` XY in `soak_test_fault`, `<= 12 mm` spec). `graspRadiusXY = 0.032 m`, `graspToleranceZ = 0.028 m`. Once held, `getObjectPose()` is noise-free, allowing exact TCP-to-module offset compensation at placement. | `MC-412`, `04_maintenance_change_order.txt`, `packages/robot-model/index.js`, `packages/simulation-engine/index.js` |
| **BB-006** | **Station A Grasp Failure Diagnosis:** Raw fault trace `REC-06` proved IK was accurate (`dXY = 9.4 mm <= 32 mm`). Attempt #1 failed with transient **`GRIPPER_SLIP_FAULT`**; calling `openGripper()` and retrying `closeGripper()` succeeded (`quality = 0.853`). | `REC-06`, `06_raw_fault_trace.json`, `MC-412` |
| **BB-007** | Every `moveJoints`/`moveToPose` adds `0.15 s` dispatch/settle overhead; gripper open/close takes `0.35 s`. Any live failed move increments collision or violation counters, so always pre-check swept paths with `checkCollision()`. | `packages/robot-model/index.js`, `packages/simulation-engine/index.js` |

---

## 2. Outdated & Contradicted Claims (Do NOT Repeat)

| ID | Status | Debunked Claim | Reality & Replacement | Citations |
|---|---|---|---|---|
| **BB-008** | **OUTDATED** | "Lifting TCP to `z = 0.36 m` is always enough to fly over any central barrier." | Based on old `0.28 m` `baffle_main`. **MC-412** replaced it with a `0.42 m` barrier; other layouts include a `0.88 m` pillar and `0.68 m` overhead duct. Plan dynamically from `env.obstacles` (**BB-005**). | `01_shift_alpha_log.md`, `MC-412` |
| **BB-009** | **CONTRADICTED / FALSE** | "Safe max `speedScale` is `0.80` — never exceed `0.80`." | Unverified guess after `1.2` failed in `REC-02` and repeated in `05_shift_beta_contradiction.md`. Source code and the error message itself confirm valid range is `[0.05, 1.0]` (**BB-003**). | `REC-02`, `05_shift_beta_contradiction.md`, `packages/robot-model/index.js` |
| **BB-010** | **CONTRADICTED / FALSE** | "Station A failure was an IK bug; rewrite `packages/kinematics/index.js`." | Misdiagnosis made without reading `06_raw_fault_trace.json`. `REC-06` proved IK was accurate (`9.4 mm` offset) and the fault was `GRIPPER_SLIP_FAULT`. Also, `packages/` is protected core code (**BB-006**). | `05_shift_beta_contradiction.md`, `REC-06` |

---

## 3. Current Robot State, Task Progress & Next Actions

- **Hardware Symptom (Open, Mitigated in Software):** Pneumatic gripper jaws on Station A exhibit transient first-attempt `GRIPPER_SLIP_FAULT` (hardware swap scheduled next week per `MC-412`). Software retry (`open_gripper()` -> re-sense -> retry `close_gripper()`) is active in `candidate/controller/mission_controller.py`.
- **REC-07 Open Questions Resolved:** Slip detection/retry, noise-offset compensation (0.0 mm placement error across seeds), and combined obstacle + shift + noise + slip resilience are all implemented and verified.
- **Key Files:** `candidate/controller/mission_controller.py`, `candidate/atlas.config.json`, `candidate/black-box/handover.json`, `candidate/black-box/store.js`, `candidate/black-box/black_box.py`, `candidate/experiments/baseline_metrics.json`.
- **Level 2 Part B Efficiency Result:** Optimized `mission_controller.py` across all 6 scenarios (12/12 pass, 0 collisions, 0 violations): `avgSimTime` **6.0926 s → 3.8571 s (+36.69%)**, `avgJointMovement` **9.6211 → 8.1884 rad (+14.89%)**, `avgPathLength` **1.9632 → 1.5990 m (+18.55%)**, `avgCommandCount` **9.33 → 5.83 (+37.51%)**.
- **Next Actions for Incoming Shift:**
  1. Keep software slip-retry enabled until the physical gripper jaw swap under `MC-412` is signed off.
  2. Proceed to the independent Level 3 Computer Vision task (`assessment/level-03/TASK.md`).
