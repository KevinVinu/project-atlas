"""
PROJECT ATLAS - Level 1 Python Mission Controller (ATLAS-6R pick-and-place).

Design (simple + deterministic):
  * Every motion is a `move_joints` between IK configurations that has already been
    validated with a swept `check_collision` (links, gripper AND carried box), so the
    simulator never sees a failing move (failed moves count as violations).
  * Transfers use a small lazy-PRM: candidate top-down waypoints are generated around the
    base (polar grid between source and destination bearings, several radii/heights),
    converted to IK configurations, and the cheapest (estimated motion time) path in the
    complete graph is searched; only edges on the current best path are collision-checked.
  * Sensor noise: the module is grasped at its measured pose (noise << 32 mm capture
    radius). Once held, its pose is reported noise-free, so the true TCP->module offset is
    measured and subtracted at placement (no XY bias is carried to Station B).
  * Gripper slip: every close is verified (`close_gripper` + `inspect_gripper`). On
    GRIPPER_SLIP_FAULT / empty grasp the jaws are reopened, the pose is re-read and the
    grasp is retried (bounded attempts).
"""

import heapq
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient  # noqa: E402

TARGET_ID_FALLBACK = "EM-01"
VMAX = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0]   # rad/s (docs/API_AND_ROBOT.md)
MOVE_OVERHEAD = 0.15                    # s per move command
FAST = 1.0                              # free-space speedScale (limit is 1.0)
SLOW = 0.6                              # near-contact speedScale
HOVER_HEIGHTS = [0.12, 0.09, 0.06, 0.16, 0.20]  # pre-grasp / pre-place clearance above target
RELEASE_LIFT = 0.004                    # release with module centre 4 mm above resting height
MAX_GRASP_ATTEMPTS = 4


def log(msg):
    print(f"[atlas-py] {msg}", flush=True)


class MissionError(RuntimeError):
    pass


class Controller:
    def __init__(self, client):
        self.c = client
        self.edge_cache = {}

    # ------------------------------------------------------------------ helpers
    def joints(self):
        return self.c.get_joint_positions()["data"]

    def ik_all(self, pos, yaw, seed):
        r = self.c.solve_ik({"position": list(pos), "yaw": yaw}, {"seedJoints": seed})
        if not r.get("ok"):
            return []
        return [s["joints"] for s in r["data"]["allSolutions"]]

    def config_free(self, q):
        r = self.c.check_collision(q)
        return r.get("ok") and not r["data"]["colliding"]

    def segment_free(self, qa, qb):
        key = (tuple(round(v, 6) for v in qa), tuple(round(v, 6) for v in qb), self.holding_key)
        if key not in self.edge_cache:
            r = self.c.check_collision({"fromJoints": qa, "toJoints": qb})
            self.edge_cache[key] = bool(r.get("ok") and not r["data"]["colliding"])
        return self.edge_cache[key]

    @staticmethod
    def move_time(qa, qb, speed=FAST):
        return max(abs(b - a) / (v * speed) for a, b, v in zip(qa, qb, VMAX)) + MOVE_OVERHEAD

    def move(self, q, speed=FAST):
        r = self.c.move_joints(q, {"speedScale": speed})
        if not r.get("ok"):
            raise MissionError(f"move_joints failed: {r.get('code')} {r.get('message')}")

    @property
    def holding_key(self):
        return self._holding

    # ------------------------------------------------------------------ planning
    def free_ik(self, pos, yaw, seed, limit=2):
        """Collision-free IK solutions for a top-down pose, closest to `seed` first."""
        out = []
        for q in self.ik_all(pos, yaw, seed):
            if self.config_free(q):
                out.append(q)
                if len(out) >= limit:
                    break
        return out

    def waypoint_nodes(self, p_start, p_goal, yaw, seed):
        th_s = math.atan2(p_start[1], p_start[0])
        th_g = math.atan2(p_goal[1], p_goal[0])
        d = math.atan2(math.sin(th_g - th_s), math.cos(th_g - th_s))
        angles = [th_s + d * f for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
        radii = [0.22, 0.32, 0.44, 0.56, 0.68]
        heights = [0.30, 0.45, 0.60, 0.75, 0.90]
        pts = []
        for th in angles:
            for r in radii:
                for z in heights:
                    pts.append((r * math.cos(th), r * math.sin(th), z))
        for p in (p_start, p_goal):  # straight up from the endpoints
            for dz in (0.15, 0.30, 0.45):
                pts.append((p[0], p[1], p[2] + dz))
        nodes = []
        for p in pts:
            nodes.extend(self.free_ik(p, yaw, seed, limit=2))
        return nodes

    def plan(self, q_start, q_goal, p_start, p_goal, yaw):
        """Lazy-PRM: returns list of joint configs (excluding start) to reach q_goal."""
        if self.segment_free(q_start, q_goal):
            return [q_goal]
        nodes = [q_start, q_goal] + self.waypoint_nodes(p_start, p_goal, yaw, q_start)
        n = len(nodes)
        log(f"planner: direct path blocked, searching {n} roadmap nodes")
        invalid = set()
        for _ in range(400):
            # Dijkstra on complete graph with estimated move time as edge cost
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
                for v in range(1, n):
                    if v == u or (min(u, v), max(u, v)) in invalid:
                        continue
                    nd = dcur + self.move_time(nodes[u], nodes[v])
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
                return [nodes[i] for i in path[1:]]
        raise MissionError("No collision-free transfer path found")

    def go(self, q_goal, p_goal, yaw, speed=FAST):
        q0 = self.joints()
        p0 = self.c.get_end_effector_pose()["data"]["position"]
        path = self.plan(q0, q_goal, p0, p_goal, yaw)
        for q in path:
            self.move(q, speed)

    @staticmethod
    def yaw_candidates(yaw):
        """Square module: jaw yaws congruent mod pi/2 are equivalent; smallest twist first."""
        base = math.atan2(math.sin(4 * yaw), math.cos(4 * yaw)) / 4.0
        cands = [base + k * math.pi / 2 for k in (0, 1, -1, 2, -2)]
        return sorted((y for y in cands if abs(y) <= math.pi), key=abs)

    def vertical_pair(self, target_fn, yaws, seed):
        """Find (yaw, hover_q, low_q, hover_pos) with a collision-free hover->low segment.
        `target_fn(yaw)` returns the low TCP position for that jaw yaw."""
        for h in HOVER_HEIGHTS:
            for yaw in yaws:
                x, y, z_low = target_fn(yaw)
                for q_hi in self.free_ik((x, y, z_low + h), yaw, seed, limit=3):
                    for q_lo in self.free_ik((x, y, z_low), yaw, q_hi, limit=1):
                        if self.segment_free(q_hi, q_lo):
                            return yaw, q_hi, q_lo, (x, y, z_low + h)
        raise MissionError(f"No collision-free vertical approach near {target_fn(yaws[0])}")

    # ------------------------------------------------------------------ mission
    def run(self):
        self._holding = False
        env = self.c.scan_environment()["data"]
        dest = env["destination"]
        target_id = dest.get("targetObjectId") or TARGET_ID_FALLBACK
        log(f"scenario={env['scenarioId']} obstacles={[o['id'] for o in env['obstacles']]}")

        held = False
        at_grasp = False  # True while the TCP sits at a validated grasp pose
        for attempt in range(1, MAX_GRASP_ATTEMPTS + 1):
            obj = self.c.get_object_pose(target_id)["data"]
            pos, size = obj["position"], obj["size"]
            log(f"attempt {attempt}: {target_id} measured at {[round(v, 4) for v in pos]}")
            if at_grasp:
                tcp = self.c.get_end_effector_pose()["data"]["position"]
                at_grasp = (math.hypot(tcp[0] - pos[0], tcp[1] - pos[1]) <= 0.015
                            and abs(tcp[2] - pos[2]) <= 0.012)
            if not at_grasp:
                yaw, q_hi, q_lo, p_hover = self.vertical_pair(
                    lambda _y, p=pos: tuple(p), self.yaw_candidates(obj["yaw"]), self.joints())
                self.go(q_hi, p_hover, yaw)
                self.move(q_lo, SLOW)
            res = self.c.close_gripper()
            grip = self.c.inspect_gripper()["data"]
            if res.get("ok") and grip.get("holdingObjectId") == target_id:
                held = True
                log(f"grasp OK (quality={grip.get('graspQuality')})")
                break
            log(f"grasp failed: {res.get('code')} - {res.get('message')}; reopening and retrying")
            self.c.open_gripper()
            if res.get("code") == "GRIPPER_SLIP_FAULT":
                at_grasp = True   # transient slip: module still in the jaws' envelope, re-sense and retry in place
            else:
                at_grasp = False
                self.move(q_hi, SLOW)  # empty grasp: back off to the hover, re-sense, re-approach
        if not held:
            raise MissionError("Unable to grasp module")
        self._holding = True
        self.edge_cache.clear()

        # True offset TCP -> module (held pose is noise-free); keep the same yaw at place
        tcp = self.c.get_end_effector_pose()["data"]["position"]
        true_obj = self.c.get_object_pose(target_id)["data"]["position"]
        off = [true_obj[i] - tcp[i] for i in range(3)]
        log(f"sensor/grasp offset dXY=({off[0] * 1000:.1f}, {off[1] * 1000:.1f}) mm")

        # Lift straight back out (retrace approach segment, already validated empty-handed)
        if self.segment_free(self.joints(), q_hi):
            self.move(q_hi, SLOW)

        surface = dest.get("surfaceZ", dest["position"][2] - size[2] / 2)
        obj_z = surface + size[2] / 2 + RELEASE_LIFT
        grasp_yaw = yaw

        def place_target(y):
            # the offset is rigid in the TCP frame: rotate it by the change in jaw yaw
            d = y - grasp_yaw
            ox = off[0] * math.cos(d) - off[1] * math.sin(d)
            oy = off[0] * math.sin(d) + off[1] * math.cos(d)
            return (dest["position"][0] - ox, dest["position"][1] - oy, obj_z - off[2])

        place_yaws = sorted(self.yaw_candidates(grasp_yaw), key=lambda y: abs(y - grasp_yaw))
        yaw, p_hi, p_lo, p_hover = self.vertical_pair(place_target, place_yaws, self.joints())
        self.go(p_hi, p_hover, yaw)
        self.move(p_lo, SLOW)

        if self.c.inspect_gripper()["data"].get("holdingObjectId") != target_id:
            raise MissionError("Module lost during transfer")
        rel = self.c.open_gripper()
        if not rel.get("ok"):
            raise MissionError(f"Release failed: {rel.get('code')} {rel.get('message')}")
        self._holding = False
        self.edge_cache.clear()

        # Retreat upward clear of the module
        q_now = self.joints()
        if self.segment_free(q_now, p_hi):
            self.move(p_hi, FAST)

        status = self.c.get_mission_status()["data"]
        log(f"mission: success={status['success']} reason={status['reason']} "
            f"placementError={status.get('placementError')}")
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
