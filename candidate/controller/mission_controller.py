"""
PROJECT ATLAS - Level 1 & Level 2 Optimized Python Mission Controller (ATLAS-6R).

Design (simple, deterministic, fast, zero violations):
  * Every motion is a `move_joints` between IK configurations pre-validated with a swept
    `check_collision` (all links, gripper AND carried box), so no live move ever fails.
  * Direct-to-grasp & direct-to-place planning: if the swept path directly to grasp/place
    is collision-free, execute it in 1 command; otherwise run a lazy-PRM over a dynamic
    polar grid between start/goal bearings using the exact ATLAS-6R trapezoidal move-time
    model (`computeJointMoveDuration` + 0.15 s command overhead) plus a joint-travel term.
  * Post-plan path shortcutting and joint-space waypoint pull-in (binary search with an
    8 mm collision safety margin) trims excess height/detour while preserving clearance.
  * All collision-free motions run at `speedScale = 1.0` (verified legal in
    `packages/robot-model/index.js`).
  * Sensor noise: grasps within the 32 mm XY / 28 mm Z capture envelope, then reads the
    noise-free held pose to subtract the exact TCP->module offset at placement.
  * Gripper slip: confirms `close_gripper()` + `inspect_gripper()`; on `GRIPPER_SLIP_FAULT`
    reopens jaws, re-senses, and retries in place (bounded attempts).
"""

import heapq
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient  # noqa: E402

TARGET_ID_FALLBACK = "EM-01"
VMAX = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0]   # rad/s (packages/robot-model/index.js)
AMAX = [5.5, 5.0, 6.0, 8.0, 8.0, 10.0]  # rad/s^2 (packages/robot-model/index.js)
MOVE_OVERHEAD = 0.15                    # s per move command
SPEED = 1.0                             # max legal speedScale (range [0.05, 1.0])
HOVER_HEIGHTS = [0.10, 0.14, 0.06, 0.18]
GRASP_Z_BIAS = 0.014                    # within 28 mm Z grasp envelope (incl. <=2.5 mm Z noise)
RELEASE_LIFT = 0.030                    # 30 mm above resting center (15 mm below 45 mm drop limit)
SMOOTH_MARGIN = 0.008                   # 8 mm clearance kept during waypoint pull-in smoothing
MAX_GRASP_ATTEMPTS = 4


def log(msg):
    print(f"[atlas-py] {msg}", flush=True)


class MissionError(RuntimeError):
    pass


class Controller:
    def __init__(self, client):
        self.c = client
        self.edge_cache = {}
        self._holding = False

    # ------------------------------------------------------------------ helpers
    def joints(self):
        return self.c.get_joint_positions()["data"]

    def ik_all(self, pos, yaw, seed):
        r = self.c.solve_ik({"position": list(pos), "yaw": yaw}, {"seedJoints": seed})
        if not r.get("ok"):
            return []
        return [s["joints"] for s in r["data"]["allSolutions"]]

    def config_free(self, q, margin=0.0):
        opts = {"safetyMargin": margin} if margin > 0 else {}
        r = self.c.check_collision(q, opts)
        return bool(r.get("ok") and not r["data"]["colliding"])

    def segment_free(self, qa, qb, margin=0.0):
        key = (
            tuple(round(v, 5) for v in qa),
            tuple(round(v, 5) for v in qb),
            self._holding,
            round(margin, 4),
        )
        if key not in self.edge_cache:
            opts = {"safetyMargin": margin} if margin > 0 else {}
            r = self.c.check_collision({"fromJoints": qa, "toJoints": qb}, opts)
            self.edge_cache[key] = bool(r.get("ok") and not r["data"]["colliding"])
        return self.edge_cache[key]

    @staticmethod
    def move_time(qa, qb, speed=SPEED):
        """Exact trapezoidal joint-space move duration + dispatch overhead."""
        tmax = 0.0
        for a, b, v, acc in zip(qa, qb, VMAX, AMAX):
            dq = abs(b - a)
            if dq < 1e-9:
                continue
            vm = v * speed
            am = acc * speed
            d_accel = (vm * vm) / am
            t = 2.0 * math.sqrt(dq / am) if dq <= d_accel else (dq / vm) + (vm / am)
            if t > tmax:
                tmax = t
        return tmax + MOVE_OVERHEAD

    @staticmethod
    def edge_cost(qa, qb, speed=SPEED):
        """Optimize simulated cycle time with a small joint-movement tie-breaker."""
        dq_sum = sum(abs(b - a) for a, b in zip(qa, qb))
        return Controller.move_time(qa, qb, speed) + 0.025 * dq_sum

    def move(self, q, speed=SPEED):
        r = self.c.move_joints(q, {"speedScale": speed})
        if not r.get("ok"):
            raise MissionError(f"move_joints failed: {r.get('code')} {r.get('message')}")

    # ------------------------------------------------------------------ planning
    def free_ik(self, pos, yaw, seed, limit=2):
        out = []
        for q in self.ik_all(pos, yaw, seed):
            if self.config_free(q):
                out.append(q)
                if len(out) >= limit:
                    break
        return out

    @staticmethod
    def yaw_candidates(yaw):
        """Square module: jaw yaws congruent mod pi/2 are equivalent; smallest twist first."""
        base = math.atan2(math.sin(4 * yaw), math.cos(4 * yaw)) / 4.0
        cands = [base + k * math.pi / 2 for k in (0, 1, -1, 2, -2)]
        return sorted((y for y in cands if abs(y) <= math.pi), key=abs)

    def pick_best_target_ik(self, target_fn, yaws, seed):
        """Select collision-free (yaw, q_target) with lowest cost from `seed`."""
        best = None
        for yaw in yaws:
            pos = target_fn(yaw)
            for q in self.free_ik(pos, yaw, seed, limit=2):
                cost = self.edge_cost(seed, q)
                if best is None or cost < best[0]:
                    best = (cost, yaw, q, pos)
        if best is None:
            raise MissionError(f"No collision-free IK near {target_fn(yaws[0])}")
        return best[1], best[2], best[3]

    def waypoint_nodes(self, p_start, p_goal, yaw, seed):
        th_s = math.atan2(p_start[1], p_start[0])
        th_g = math.atan2(p_goal[1], p_goal[0])
        d = math.atan2(math.sin(th_g - th_s), math.cos(th_g - th_s))
        angles = [th_s + d * f for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
        radii = [0.24, 0.34, 0.44, 0.54, 0.66]
        heights = [0.28, 0.38, 0.50, 0.64, 0.80]
        pts = []
        for th in angles:
            ct, st = math.cos(th), math.sin(th)
            for r in radii:
                for z in heights:
                    pts.append((r * ct, r * st, z))
        for p in (p_start, p_goal):
            for dz in (0.10, 0.22, 0.36):
                pts.append((p[0], p[1], p[2] + dz))
        nodes = []
        for p in pts:
            nodes.extend(self.free_ik(p, yaw, seed, limit=1))
        return nodes

    def smooth_path(self, q_start, waypoints):
        """Shortcut redundant waypoints and pull intermediate nodes closer to chord with safety margin."""
        pts = [q_start] + list(waypoints)

        # 1. Greedy shortcutting (skip intermediate nodes if direct swept segment is free)
        i = 0
        while i < len(pts) - 2:
            jumped = False
            for j in range(len(pts) - 1, i + 1, -1):
                if self.segment_free(pts[i], pts[j]):
                    pts = pts[: i + 1] + pts[j:]
                    jumped = True
                    break
            if not jumped:
                i += 1

        # 2. Binary-search pull-in of intermediate joint waypoints toward chord midpoint
        for idx in range(1, len(pts) - 1):
            qa, qm, qb = pts[idx - 1], pts[idx], pts[idx + 1]
            chord_mid = [0.5 * (a + b) for a, b in zip(qa, qb)]
            lo, hi = 0.0, 1.0  # alpha=0 is chord_mid (shortest), alpha=1 is original qm
            best_q = qm
            best_cost = self.edge_cost(qa, qm) + self.edge_cost(qm, qb)
            for _ in range(5):
                alpha = 0.5 * (lo + hi)
                cand = [c + alpha * (m - c) for c, m in zip(chord_mid, qm)]
                if (
                    self.config_free(cand, margin=SMOOTH_MARGIN)
                    and self.segment_free(qa, cand, margin=SMOOTH_MARGIN)
                    and self.segment_free(cand, qb, margin=SMOOTH_MARGIN)
                ):
                    cost = self.edge_cost(qa, cand) + self.edge_cost(cand, qb)
                    if cost < best_cost:
                        best_cost = cost
                        best_q = cand
                    hi = alpha
                else:
                    lo = alpha
            pts[idx] = best_q

        return pts[1:]

    def plan(self, q_start, q_goal, p_start, p_goal, yaw):
        """Lazy-PRM + smoothing: returns list of joint configs (excluding start) to reach q_goal."""
        if self.segment_free(q_start, q_goal):
            return [q_goal]
        nodes = [q_start, q_goal] + self.waypoint_nodes(p_start, p_goal, yaw, q_start)
        n = len(nodes)
        log(f"planner: direct path blocked, searching {n} roadmap nodes")
        invalid = set()
        for _ in range(400):
            dist = [math.inf] * n
            prev = [-1] * n
            dist[0] = 0.0
            heap = [(0.0, 0)]
            while heap:
                dcur, u = heapq.heappop(heap)
                if dcur > dist[u]:
                    continue
                if u == 1:
                    break
                qu = nodes[u]
                for v in range(1, n):
                    if v == u or (min(u, v), max(u, v)) in invalid:
                        continue
                    nd = dcur + self.edge_cost(qu, nodes[v])
                    if nd < dist[v] - 1e-12:
                        dist[v] = nd
                        prev[v] = u
                        heapq.heappush(heap, (nd, v))
            if dist[1] == math.inf:
                break
            path = [1]
            while path[-1] != 0:
                path.append(prev[path[-1]])
            path.reverse()
            ok = True
            for a, b in zip(path, path[1:]):
                if not self.segment_free(nodes[a], nodes[b]):
                    invalid.add((min(a, b), max(a, b)))
                    ok = False
                    break
            if ok:
                raw = [nodes[i] for i in path[1:]]
                return self.smooth_path(q_start, raw)
        raise MissionError("No collision-free transfer path found")

    def go(self, q_goal, p_goal, yaw, speed=SPEED):
        q0 = self.joints()
        p0 = self.c.get_end_effector_pose()["data"]["position"]
        path = self.plan(q0, q_goal, p0, p_goal, yaw)
        for q in path:
            self.move(q, speed)

    def safe_hover_ik(self, pos, yaw, seed):
        for h in HOVER_HEIGHTS:
            for q in self.free_ik((pos[0], pos[1], pos[2] + h), yaw, seed, limit=2):
                if self.segment_free(seed, q):
                    return q
        return None

    # ------------------------------------------------------------------ mission
    def run(self):
        self._holding = False
        env = self.c.scan_environment()["data"]
        dest = env["destination"]
        target_id = dest.get("targetObjectId") or TARGET_ID_FALLBACK
        log(f"scenario={env['scenarioId']} obstacles={[o['id'] for o in env['obstacles']]}")

        held = False
        at_grasp = False
        yaw = 0.0
        for attempt in range(1, MAX_GRASP_ATTEMPTS + 1):
            obj = self.c.get_object_pose(target_id)["data"]
            pos, size = obj["position"], obj["size"]
            grasp_pos = (pos[0], pos[1], pos[2] + GRASP_Z_BIAS)
            log(f"attempt {attempt}: {target_id} measured at {[round(v, 4) for v in pos]}")
            if at_grasp:
                tcp = self.c.get_end_effector_pose()["data"]["position"]
                at_grasp = (
                    math.hypot(tcp[0] - pos[0], tcp[1] - pos[1]) <= 0.015
                    and abs(tcp[2] - pos[2]) <= 0.022
                )
            if not at_grasp:
                yaw, q_grasp, p_grasp = self.pick_best_target_ik(
                    lambda _y, p=grasp_pos: p,
                    self.yaw_candidates(obj["yaw"]),
                    self.joints(),
                )
                self.go(q_grasp, p_grasp, yaw)
            res = self.c.close_gripper()
            grip = self.c.inspect_gripper()["data"]
            if res.get("ok") and grip.get("holdingObjectId") == target_id:
                held = True
                log(f"grasp OK (quality={grip.get('graspQuality')})")
                break
            log(f"grasp failed: {res.get('code')} - {res.get('message')}; reopening and retrying")
            self.c.open_gripper()
            if res.get("code") == "GRIPPER_SLIP_FAULT":
                at_grasp = True
            else:
                at_grasp = False
                q_back = self.safe_hover_ik(pos, yaw, self.joints())
                if q_back is not None:
                    self.move(q_back)
        if not held:
            raise MissionError("Unable to grasp module")
        self._holding = True
        self.edge_cache.clear()

        # Measure exact noise-free TCP -> module offset while held
        tcp = self.c.get_end_effector_pose()["data"]["position"]
        true_obj = self.c.get_object_pose(target_id)["data"]["position"]
        off = [true_obj[i] - tcp[i] for i in range(3)]
        log(f"sensor/grasp offset dXY=({off[0] * 1000:.1f}, {off[1] * 1000:.1f}) mm")

        surface = dest.get("surfaceZ", dest["position"][2] - size[2] / 2)
        obj_z = surface + size[2] / 2 + RELEASE_LIFT
        grasp_yaw = yaw

        def place_target(y):
            d = y - grasp_yaw
            ox = off[0] * math.cos(d) - off[1] * math.sin(d)
            oy = off[0] * math.sin(d) + off[1] * math.cos(d)
            return (dest["position"][0] - ox, dest["position"][1] - oy, obj_z - off[2])

        place_yaws = sorted(self.yaw_candidates(grasp_yaw), key=lambda y: abs(y - grasp_yaw))
        yaw, q_place, p_place = self.pick_best_target_ik(place_target, place_yaws, self.joints())
        self.go(q_place, p_place, yaw)

        if self.c.inspect_gripper()["data"].get("holdingObjectId") != target_id:
            raise MissionError("Module lost during transfer")
        rel = self.c.open_gripper()
        if not rel.get("ok"):
            raise MissionError(f"Release failed: {rel.get('code')} {rel.get('message')}")
        self._holding = False
        self.edge_cache.clear()

        status = self.c.get_mission_status()["data"]
        log(
            f"mission: success={status['success']} reason={status['reason']} "
            f"placementError={status.get('placementError')}"
        )
        return status


def run_mission(client: AtlasClient):
    return Controller(client).run()


if __name__ == "__main__":
    atlas = AtlasClient()
    try:
        run_mission(atlas)
    except MissionError as exc:
        log(f"MISSION ABORTED: {exc}")
        sys.exit(1)
