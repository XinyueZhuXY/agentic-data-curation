"""Base class of the GaP connectors for robots that GaP's own robosuite connector does not cover (dexterous hands, whole-body
inverse kinematics, a mobile base).

`gap.execute` needs a connector with `tool_registry`, `reset` and `get_observation`. A benchmark's subclass adds its robot's
motion tools and gives this class

  entities()        name -> (kind, MuJoCo body) of the task's objects, fixtures and articulated parts
  features()        name -> dict of the task's named geometric features
  scene()           the task's privileged state as a dict of poses (4x4), vectors, numbers and flags
  hand_pose(arm)    world pose of a hand's grip site
  geoms(name)       geom ids of an entity or of the robot's hand
  condition(c, sc)  (value, detail) of the benchmark's own conditions, or None

Every control step goes through `stepper` (in a collection this is the step gate that records, perturbs and ends the
episode). `sim.*` tools only read the simulator."""
from __future__ import annotations

import random

import numpy as np

from benchmarks.gap_common import sim_state as sim
from benchmarks.gap_common.cameras import Cameras
from benchmarks.gap_common.geometry import pose_error, tilt_deg, to_se3, translate, vec, wxyz, xyz


class Connector:
    SCENE_DECIMALS = None   # decimals of the vectors in sim.get_scene_state (None: as they are)

    def __init__(self, env, stepper=None, seed=None):
        from gap_core.tools import ToolRegistry
        self.env = env
        self.raw = env.env
        self.stepper = stepper if stepper is not None else self.raw
        self.seed = seed
        self.t = 0
        self.cameras = Cameras(env)
        self.tool_registry = ToolRegistry()
        for name, (fn, summary) in {**self.robot_tools(), **self.cameras.tools(), **self.sim_tools()}.items():
            self.tool_registry.register_callable(name, fn, summary=summary)

    # ---- episode
    def reset(self, seed=None):
        s = self.seed if seed is None else seed
        if s is not None:
            np.random.seed(int(s) % (2 ** 32))
            random.seed(int(s))
        obs = self.env.reset(s)
        self.t = 0
        self.start_motion()
        return obs

    def start_motion(self):
        """Set the motion backend to the robot's state after a reset."""
        raise NotImplementedError

    def step(self, action):
        self.stepper.step(np.asarray(action, float))
        self.t += 1

    # ---- what a benchmark provides
    def robot_tools(self) -> dict:
        """name -> (function, summary) of the robot.* tools"""
        raise NotImplementedError

    def entities(self) -> dict:
        raise NotImplementedError

    def features(self) -> dict:
        raise NotImplementedError

    def scene(self) -> dict:
        raise NotImplementedError

    def hand_pose(self, arm_id=0):
        raise NotImplementedError

    def geoms(self, name) -> set:
        return sim.body_geom_ids(self.env, self.body(name))

    def condition(self, c, sc):
        return None

    # ---- shared by the robot.* tools
    def observation(self, out: dict, cameras, width, height) -> dict:
        """`out` with the step count and, when asked for, one frame per camera."""
        out = {"t": self.t, **out}
        if cameras:
            out["cameras"] = self.cameras.frames(cameras, width, height)
        return out

    def reach(self, targets: dict, step, max_steps, pos_tol, rot_tol, settled=lambda: True):
        """Step until every hand of `targets` {arm: pose} is within the tolerances and `settled()` holds:
        (reached, {arm: errors}, steps)."""
        def errors():
            return {a: pose_error(self.hand_pose(a), T) for a, T in targets.items()}

        def ok(errs):
            return all(p < pos_tol and r < rot_tol for p, r in errs.values())
        k = 0
        for k in range(1, int(max_steps) + 1):
            step()
            if ok(errors()) and settled():
                break
        errs = errors()
        return ok(errs), errs, k

    @staticmethod
    def reach_result(ok, err, k, max_steps, raise_on_fail) -> dict:
        if not ok and raise_on_fail:
            from gap_core.errors import ToolError
            raise ToolError("robot.go_to_pose",
                            f"not reached in {max_steps} steps (pos {err[0]:.4f} m, rot {err[1]:.3f} rad)")
        return {"reached": ok, "pos_err_m": err[0], "rot_err_rad": err[1], "steps": k}

    def sweep(self, start, direction, distance, speed, step, stop_when, max_steps) -> dict:
        """Call `step(goal)` with the pose `start` moved along a world direction, `speed` m further every time."""
        d = np.asarray(direction, float)
        d = d / max(1e-9, np.linalg.norm(d))
        k, stopped = 0, False
        for k in range(1, int(max_steps) + 1):
            step(translate(start, d * min(distance, speed * k)))
            stopped = stop_when is not None and self.evaluate(stop_when)[0]
            if stopped or speed * k >= distance:
                break
        return {"stopped_by_condition": stopped, "steps": k, "moved_m": float(min(distance, speed * k))}

    # ---- sim.* (read only)
    def sim_tools(self) -> dict:
        """name -> (function, summary) of the sim.* tools"""
        return {
            "sim.list_objects": (self._list_objects, "The task's entities and named features."),
            "sim.get_object_pose": (
                self._get_object_pose, "World pose of an entity's body (or of any MuJoCo body)."),
            "sim.get_object_obb": (
                self._get_object_obb, "Oriented bounding box (half extents) of an entity's collision geometry."),
            "sim.get_feature": (self._get_feature, "A named geometric feature of the task (sim.list_objects names them)."),
            "sim.get_articulation": (
                self._get_articulation, "An articulated part: joint position, limits, axis or direction of motion."),
            "sim.get_scene_state": (self.scene_state, "The task's full privileged state."),
            "sim.evaluate_condition": (
                self._evaluate_condition, "Evaluate a condition on the live state (flag, touching, near, upright, "
                                          "success and the task's own; all/any/not)."),
            "sim.get_success": (self._get_success, "The task's own success check now, and the step count."),
        }

    def body(self, name: str) -> str:
        """An entity's MuJoCo body; any other name is taken as a body name."""
        ent = self.entities()
        return ent[name][1] if name in ent else name

    def point(self, name):
        """World position of an entity or (arm id) of a hand."""
        if str(name).isdigit():
            return self.hand_pose(int(name))[:3, 3]
        return sim.body_pose(self.env, self.body(name))[:3, 3]

    def _list_objects(self) -> dict:
        return {"objects": [{"name": n, "kind": kind, "body": body, "movable": kind == "object",
                             "position": vec(sim.body_pose(self.env, body)[:3, 3])}
                            for n, (kind, body) in self.entities().items()],
                "features": list(self.features())}

    def _get_object_pose(self, object_name: str) -> dict:
        return {"name": object_name, "pose": to_se3(sim.body_pose(self.env, self.body(object_name)))}

    def _get_object_obb(self, object_name: str) -> dict:
        """Oriented box of an entity's collision geometry, in its body frame (half extents)."""
        body = self.body(object_name)
        pts = sim.collision_points(self.env, body)
        if not len(pts):
            return {"name": object_name, "error": "no collision geometry"}
        T = sim.body_pose(self.env, body)
        local = (pts - T[:3, 3]) @ T[:3, :3]
        lo, hi = local.min(0), local.max(0)
        return {"name": object_name, "obb": {"center": xyz(T[:3, :3] @ ((lo + hi) / 2) + T[:3, 3]),
                                             "extent": xyz((hi - lo) / 2), "orientation": wxyz(T[:3, :3])}}

    def _get_feature(self, feature_name: str) -> dict:
        f = self.features()
        if feature_name not in f:
            return {"error": f"unknown feature {feature_name}; known: {sorted(f)}"}
        return dict(f[feature_name], name=feature_name)

    def _get_articulation(self, articulation_name: str = "") -> dict:
        return {"error": "this task has no articulation"}

    def scene_state(self) -> dict:
        """Every value of the task's privileged state: poses as Se3Pose, vectors as lists, flags as booleans."""
        return self.to_json(self.scene())

    def to_json(self, v):
        if isinstance(v, np.ndarray):
            if v.shape == (4, 4):
                return to_se3(v)
            return (v if self.SCENE_DECIMALS is None else np.round(v, self.SCENE_DECIMALS)).tolist()
        if isinstance(v, dict):
            return {k: self.to_json(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [self.to_json(x) for x in v]
        return v.item() if isinstance(v, np.generic) else v

    def evaluate(self, c) -> tuple:
        """(value, detail) of a condition."""
        for key, join in (("all", all), ("any", any)):
            if key in c:
                r = [self.evaluate(x)[0] for x in c[key]]
                return join(r), r
        if "not" in c:
            v = self.evaluate(c["not"])[0]
            return not v, v
        if "touching" in c:
            a, b = c["touching"]
            return sim.touching(self.env, self.geoms(a), self.geoms(b)), None
        if "near" in c:
            n = c["near"]
            dist = float(np.linalg.norm(self.point(n["a"]) - self.point(n["b"])))
            return dist <= float(n.get("max_m", 0.05)), dist
        if "upright" in c:
            u = c["upright"]
            angle = tilt_deg(sim.body_pose(self.env, self.body(u["name"])))
            return angle <= float(u.get("max_deg", 10)), angle
        if "success" in c:
            return self.env.success(), None
        sc = self.scene()
        own = self.condition(c, sc)
        if own is not None:
            return own
        if "flag" in c:
            v = sc[c["flag"]]
            return bool(v), v
        raise ValueError(f"unknown condition {c}")

    def _evaluate_condition(self, condition: dict) -> dict:
        """Evaluate a condition on the live state. {"all": [...]}, {"any": [...]} and {"not": c} combine conditions."""
        value, detail = self.evaluate(condition)
        return {"value": bool(value), "detail": self.to_json(detail)}

    def _get_success(self) -> dict:
        return {"success": self.env.success(), "step": self.t}
