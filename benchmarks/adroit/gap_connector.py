"""GaP connector of Adroit Door: one dexterous hand on a floating arm. The palm follows a target that moves toward the goal
by at most MAX_POS and MAX_ROT per step. Motion and scene state are in skills.py, the shared `sim.*` and camera tools in
benchmarks/gap_common. The tools accept GaP's `arm_id`, which has no effect for a single arm."""
from __future__ import annotations

import numpy as np

from benchmarks.adroit import skills as S
from benchmarks.gap_common import sim_state as sim
from benchmarks.gap_common.connector import Connector
from benchmarks.gap_common.geometry import from_se3, pose, rotate_about, step_toward, to_se3, vec

MAX_POS, MAX_ROT = 0.012, 0.06   # m, rad per control step


class AdroitConnector(Connector):
    def __init__(self, env, stepper=None, seed=None):
        self.control = S.Controller(env)
        super().__init__(env, stepper, seed)
        self.start_motion()

    def start_motion(self):
        self.control.start()
        self.target = S.palm(self.env)   # the commanded palm pose, moving toward the goal
        self.goal = self.target.copy()

    def move(self, fingers=None, max_pos=MAX_POS):
        self.target = step_toward(self.target, self.goal, max_pos, MAX_ROT)
        self.step(self.control.action(self.target, fingers))

    # ---- robot.*
    def robot_tools(self) -> dict:
        return {
            "robot.get_ee_pose": (self._get_ee_pose, "World pose of the palm."),
            "robot.get_observation": (
                self.get_observation, "Palm pose and target, arm/wrist and finger joints, finger command, step count; "
                                      "cameras='all' or a list of names adds one frame per camera (as "
                                      "robot.get_camera_frame)."),
            "robot.go_to_pose": (
                self._go_to_pose, "Move the palm to a world pose (arm and wrist inverse kinematics); returns reached "
                                  "and errors."),
            "robot.move_linear": (
                self._move_linear, "Move the palm along a world direction (push, pull, lift), optional stop condition."),
            "robot.rotate_palm": (
                self._rotate_palm, "Rotate the palm about a world axis through a point (turn a handle, swing about a "
                                   "hinge)."),
            "robot.set_goal": (self._set_goal, "Set the palm goal without waiting (it moves during later steps)."),
            "robot.set_hand": (
                self._set_hand, "Command a named hand shape (robot.describe_hand) with a closure, or 22 finger joint "
                                "targets."),
            "robot.open_gripper": (self._open_gripper, "Open the hand."),
            "robot.close_gripper": (
                self._close_gripper, "Close the hand into a shape (default power); fraction = remaining opening."),
            "robot.wait": (self._wait, "Hold the current palm goal and finger command for N control steps."),
            "robot.describe_hand": (
                self._describe_hand, "Joint names, ranges, the named hand shapes and the motion backend."),
        }

    def _get_ee_pose(self, arm_id: int = 0) -> dict:
        return {"pose": to_se3(S.palm(self.env)), "arm_id": 0}

    def get_observation(self, cameras=None, width: int = 512, height: int = 512) -> dict:
        q = self.env.handles()[1].qpos
        return self.observation({"palm_pose": to_se3(S.palm(self.env)), "palm_target": to_se3(self.target),
                                 "arm_wrist_joints": vec(q[:S.NW]), "finger_joints": vec(q[S.NW:S.N_ROBOT]),
                                 "finger_command": vec(self.control.fingers)}, cameras, width, height)

    def _go_to_pose(self, pose: dict, max_steps: int = 60, pos_tol: float = 0.01, rot_tol: float = 0.1,
                    speed: float = MAX_POS, raise_on_fail: bool = False, position_only: bool = False,
                    arm_id: int = 0) -> dict:
        """Move the palm to a world pose: the target moves toward it at most `speed` m (and 0.06 rad) per step; returns
        when the measured palm is within pos_tol / rot_tol (or after max_steps). position_only: only the palm's position
        is reached, its orientation is free and rot_tol is not checked."""
        self.goal, self.control.position_only = from_se3(pose), position_only
        ok, errs, k = self.reach({0: self.goal}, lambda: self.move(max_pos=speed), max_steps, pos_tol,
                                 np.inf if position_only else rot_tol,
                                 settled=lambda: np.allclose(self.target, self.goal))
        self.control.position_only = False
        return self.reach_result(ok, errs[0], k, max_steps, raise_on_fail)

    def _move_linear(self, direction: list, distance: float, speed: float = 0.008, stop_when: dict | None = None,
                     max_steps: int = 100, position_only: bool = False, arm_id: int = 0) -> dict:
        """Move the palm target along a world direction by `distance` m at `speed` m per step (orientation kept, or left
        free with position_only); stop_when = a sim.evaluate_condition condition that ends the motion early."""
        def step(goal):
            self.goal = goal
            self.move(max_pos=speed)
        self.control.position_only = position_only
        out = self.sweep(self.target.copy(), direction, distance, speed, step, stop_when, max_steps)
        self.control.position_only = False
        return out

    def _rotate_palm(self, axis: list, angle: float, point: list | None = None, rate: float = 0.05,
                     stop_when: dict | None = None, max_steps: int = 100, position_only: bool = False,
                     arm_id: int = 0) -> dict:
        """Rotate the palm target by `angle` rad about the world line through `point` (default: the palm) along `axis`,
        `rate` rad per step; stop_when ends it early; position_only: follow the arc's positions only."""
        start = self.target.copy()
        center = start[:3, 3].copy() if point is None else point
        n = max(1, int(np.ceil(abs(angle) / max(1e-4, rate))))
        self.control.position_only = position_only
        k, stopped = 0, False
        for k in range(1, min(n, int(max_steps)) + 1):
            self.goal = self.target = rotate_about(start, axis, angle * k / n, center)
            self.step(self.control.action(self.target))
            stopped = stop_when is not None and self.evaluate(stop_when)[0]
            if stopped:
                break
        self.control.position_only = False
        return {"stopped_by_condition": stopped, "steps": k, "rotated_rad": angle * k / n}

    def _set_goal(self, pose: dict, arm_id: int = 0) -> dict:
        """Set the palm goal without waiting (it moves there during the steps of the following tools)."""
        self.goal = from_se3(pose)
        return {"ok": True}

    def _set_hand(self, shape: str = "open", closure: float = 1.0, settle_steps: int = 8, joints: list | None = None,
                  arm_id: int = 0) -> dict:
        """Command the fingers: a named shape scaled by closure in [0, 1] (0 = open), or 22 finger joint targets in
        radians (order: robot.describe_hand); holds the palm for settle_steps."""
        h = np.asarray(joints, float) if joints is not None else S.hand(shape, closure)
        if h.shape != (len(S.FINGERS),):
            raise ValueError(f"joints: {len(S.FINGERS)} finger joint targets (robot.describe_hand gives the order)")
        for _ in range(max(1, int(settle_steps))):
            self.move(fingers=h)
        return {"finger_command": vec(h)}

    def _open_gripper(self, settle_steps: int = 8, arm_id: int = 0) -> dict:
        return self._set_hand("open", 1.0, settle_steps)

    def _close_gripper(self, settle_steps: int = 8, shape: str = "power", fraction: float = 0.0, arm_id: int = 0) -> dict:
        """Close the hand into `shape`; fraction = remaining opening (1 open .. 0 fully closed), GaP's convention."""
        return self._set_hand(shape, 1.0 - float(np.clip(fraction, 0.0, 1.0)), settle_steps)

    def _wait(self, steps: int = 10) -> dict:
        for _ in range(max(1, int(steps))):
            self.move()
        return {"t": self.t}

    def _describe_hand(self, arm_id: int = 0) -> dict:
        m, _ = self.env.handles()
        return {"arm_wrist_joints": S.ARM_WRIST, "finger_joints": S.FINGERS,
                "ranges": {j: vec(m.joint(j).range) for j in S.ARM_WRIST + S.FINGERS},
                "shapes": {k: vec(v) for k, v in S.SHAPES.items()},
                "motion": "palm target, reached by inverse kinematics over the arm and wrist joints every step, at most "
                          "1.2 cm / 0.06 rad per step; fingers: joint targets"}

    # ---- sim.*
    def sim_tools(self) -> dict:
        return {**super().sim_tools(), "sim.get_contacts": (
            self._get_contacts, "Every contact between the hand and anything else (bodies, position, normal force).")}

    def entities(self) -> dict:
        return S.ENTITIES

    def body(self, name):
        return S.PARTS.get(name) or super().body(name)

    def scene(self) -> dict:
        return S.scene(self.env)

    def hand_pose(self, arm_id=0):
        return S.palm(self.env)

    def geoms(self, name) -> set:
        return S.geoms(self.env, "hand" if str(name).isdigit() else name)

    def point(self, name):
        own = {"handle": "lever_center", "handle_tip": "handle"}.get(name)
        if own:
            return self.scene()[own]
        return super().point(0 if name == "palm" else name)

    def features(self) -> dict:
        sc = self.scene()
        return {"handle": {"pose": to_se3(pose(sc["lever_center"], sc["latch"][:3, :3])), "center": vec(sc["lever_center"]),
                           "axis": vec(sc["lever_axis"]), "half_length_m": sc["lever_half_length"],
                           "radius_m": sc["lever_radius"], "tip": vec(sc["handle"]), "turn_axis": vec(sc["latch_axis"]),
                           "turn_center": vec(sc["latch"][:3, 3])},
                "hinge": {"point": vec(sc["hinge_point"]), "axis": vec(sc["hinge_axis"])},
                "door_face": {"normal": vec(sc["door_normal"]), "pose": to_se3(sc["door"])}}

    def _list_objects(self) -> dict:
        return {**super()._list_objects(), "articulations": ["door", "latch"], "hand_parts": sorted(S.PARTS)}

    def _get_articulation(self, articulation_name: str = "door") -> dict:
        sc = self.scene()
        if articulation_name == "door":
            return {"name": "door", "kind": "revolute", "angle_rad": sc["door_hinge"],
                    "limits_rad": sc["door_hinge_range"], "open_at_rad": S.OPEN_ANGLE, "axis": vec(sc["hinge_axis"]),
                    "point": vec(sc["hinge_point"]), "progress_open": float(min(1.0, sc["door_hinge"] / S.OPEN_ANGLE))}
        if articulation_name in ("latch", "handle"):
            return {"name": "latch", "kind": "revolute", "angle_rad": sc["latch_angle"], "limits_rad": sc["latch_range"],
                    "axis": vec(sc["latch_axis"]), "point": vec(sc["latch"][:3, 3]),
                    "note": "positive = the handle lever turned down (its tip moves down)"}
        return {"error": "articulations: door, latch"}

    def _get_contacts(self) -> dict:
        """Every contact between the hand and anything else: hand body, other body, world position, normal force (N)."""
        return {"contacts": [{"hand_body": a, "other": b, "position": vec(p), "force_n": f}
                             for a, b, p, _, f in sim.contacts(self.env, self.geoms("hand"))]}

    def condition(self, c, sc):
        if "holding" in c:   # enough fingers (middle or distal segment) touch the entity
            n = c["holding"] if isinstance(c["holding"], dict) else {}
            target = sim.body_geom_ids(self.env, self.body(n.get("name", "handle")))
            fingers = [f for f, b in S.FINGER_BODIES.items()
                       if sim.touching(self.env, sim.body_geom_ids(self.env, b.replace("distal", "middle")), target)]
            return len(fingers) >= int(n.get("min_fingers", 2)), fingers
        if "articulation" in c:
            a = c["articulation"]
            q = sc["door_hinge"] if a.get("name", "door") == "door" else sc["latch_angle"]
            return ("below" not in a or q < a["below"]) and ("above" not in a or q > a["above"]), q
