# LEVEL 2 — The Black Box & Efficiency Challenge

**Time budget:** 55 minutes  
**Objective:** Complete two real-world production engineering tasks on **ATLAS-6R**:
1. **Part A — The Black Box (Shift Handover):** Distill 7 messy, contradictory shift logs in `assessment/level-02/shift-records/` into a clean, persistent handover system under `candidate/black-box/` so a fresh AI chat or teammate immediately knows what is true vs. outdated without re-reading raw logs.
2. **Part B — Efficiency Optimization:** Capture your Level 1 baseline across all 6 scenarios (including the newly released `efficiency_corridor`), diagnose bottlenecks, and measurably improve cycle time/efficiency while preserving 100% reliability and fault recovery.

---

## Problem Statement

### Part A — Engineering Black Box (Shift Handover)
Previous engineers left 7 imperfect records in `assessment/level-02/shift-records/`. Some facts are verified against the simulator source code, while others are **outdated** (e.g., an old barrier height), **contradicted** by source code (e.g., an incorrect speed cap assumption), or **misdiagnosed** (e.g., blaming IK instead of the real gripper slip fault).

Build a lightweight, persistent handover inside `candidate/black-box/` using **any language or format** (e.g., `handover.json` / `handover.md` + a small lookup script in Python or JS, `candidate/black-box/store.js`, or SQLite) that lets a **brand-new LLM chat or teammate (with zero prior context)** immediately answer:
1. **What are the verified facts & physical limits** (citing exact shift records or source files such as `MC-412`, `REC-06`, `packages/robot-model/index.js`)?
2. **Which claims in the old logs are outdated or false** (so nobody repeats debunked assumptions)?
3. **What changed in the workcell, which code files matter, and what should the next engineer do?**

### Part B — Efficiency Optimization
A new benchmark scenario (`efficiency_corridor`, combining a lower baffle and an overhead duct) has been unlocked in `scenarios/public/`.

1. **Save your Level 1 baseline BEFORE optimizing:**
   ```bash
   npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --save-baseline
   ```
   This saves `candidate/experiments/baseline_metrics.json`.
2. **Diagnose, hypothesize, optimize, and measure:** Improve `simTime` (simulated seconds), `totalJointMovement` (total radians across all 6 joints), `endEffectorPathLength` (TCP meters), and/or `commandCount` (each move adds `0.15 s` dispatch/settle overhead). Compare every iteration against your saved baseline:
   ```bash
   npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline
   ```

---

## Constraints

1. **100% reliability:** Zero collisions and zero limit violations across all 6 scenarios (`baseline`, `obstacle_barrier`, `obstacle_pillar_shifted`, `obstacle_inner_block`, `efficiency_corridor`, and `soak_test_fault`).
2. **No rule-breaking shortcuts:** Do **not** exceed `speedScale = 1.0`, weaken collision detection, skip pick/place, hardcode scenario waypoints, or modify `packages/` or `scenarios/public/`.
3. **Persistence & grounding:** The Black Box under `candidate/black-box/` must persist to disk across process restarts, clearly separate **verified facts** from **outdated/contradicted claims**, and include concrete citations to shift records or source files.
4. **Measured comparison:** Capture `candidate/experiments/baseline_metrics.json` before optimizing and document at least one optimization hypothesis, before/after metrics, and the trade-off accepted.

---

## Expected Outputs

1. **Persistent Black Box handover** saved inside `candidate/black-box/` (with verified vs. outdated/false claims, citations, and next actions).
2. **Optimized mission controller** passing all 6 scenarios cleanly, with saved `candidate/experiments/baseline_metrics.json` and documented before/after optimization notes (`candidate/experiments/OPTIMIZATION_NOTES.md` or inside `candidate/notes/level-02-answers.md`).
3. **Validated Level 2 pass record** saved in `assessment/results.json` by running `npm run validate -- --level 2`.
4. **Engineering answers** to [`QUESTIONNAIRE.md`](./QUESTIONNAIRE.md) saved in `candidate/notes/level-02-answers.md`.

### How to Validate & Continue

```bash
npm run validate -- --level 2
```

Commit `candidate/` and `assessment/results.json`, push to your named branch (`git push -u origin <your-name>`), and then proceed to the independent **Level 3** Computer Vision task in [`assessment/level-03/TASK.md`](../level-03/TASK.md).
