"""GaP connector of the RoboCasa kitchen tasks: one arm with a parallel gripper on a mobile base. Motion and scene state are in
skills.py, the shared `sim.*` and camera tools in benchmarks/gap_common. The arm's tools accept GaP's `arm_id`, which has no
effect for a single arm."""
from __future__ import annotations

import numpy as np

from benchmarks.gap_common import sim_state as sim
from benchmarks.gap_common.connector import Connector
from benchmarks.gap_common.geometry import from_se3, pose, to_se3, vec
from benchmarks.robocasa_kitchen import skills as S

BASE_GAIN = np.array([15.0, 15.0, 6.0])   # base velocity command per m, m, rad of error
BASE_MIN = 0.3                            # smallest command of an axis that is not there yet (joint friction holds less)
BASE_SETTLE = 3                           # control steps held after a base motion
STALL_STEPS, STALL = 15, (0.005, 0.01)    # the base is blocked when it moves less than this (m, rad) in so many steps


def yaw_of(T) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))


def wrapped(angle) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class KitchenConnector(Connector):
    SCENE_DECIMALS = 6

    def __init__(self, env, stepper=None, seed=None):
        self.robot = S.PandaOmron(env)
        super().__init__(env, stepper, seed)

    def start_motion(self):
        self.robot.start()

    # ---- robot.*
    def robot_tools(self) -> dict:
        return {
            "robot.get_ee_pose": (self._get_ee_pose, "World pose of the gripper's grip site."),
            "robot.get_observation": (
                self.get_observation, "Grip-site pose, gripper command / opening / grasp, base pose, step count; "
                                      "cameras='all' or a list of names adds one frame per camera (as "
                                      "robot.get_camera_frame)."),
            "robot.go_to_pose": (
                self._go_to_pose, "Move the grip site to a world pose (closed loop); returns reached and errors."),
            "robot.move_linear": (
                self._move_linear, "Move the grip site along a world direction (lift/lower/push), optional stop "
                                   "condition."),
            "robot.set_goal": (self._set_goal, "Set the grip-site goal without waiting (it moves during later steps)."),
            "robot.open_gripper": (self._open_gripper, "Open the gripper."),
            "robot.close_gripper": (
                self._close_gripper, "Close the gripper; returns finger opening and whether the object is grasped."),
            "robot.set_gripper": (self._set_gripper, "Raw gripper command in [-1 open, 1 close]."),
            "robot.wait": (self._wait, "Hold the current goal and gripper command for N control steps."),
            "robot.get_base_pose": (
                self._get_base_pose, "The mobile base's world pose (x, y, yaw) and base/torso joints."),
            "robot.move_base": (
                self._move_base, "Drive the base to a world (x, y, yaw) or by forward/side/turn in its own frame."),
            "robot.describe_robot": (self._describe_robot, "The action layout, the arm's control frame and scales."),
        }

    def _get_ee_pose(self, arm_id: int = 0) -> dict:
        return {"pose": to_se3(self.hand_pose()), "arm_id": 0}

    def _base(self) -> dict:
        B = self.robot.base_pose()
        return {"pose": to_se3(B), "x": float(B[0, 3]), "y": float(B[1, 3]), "yaw": yaw_of(B)}

    def get_observation(self, cameras=None, width: int = 512, height: int = 512) -> dict:
        b = self._base()
        return self.observation({"ee_pose": to_se3(self.hand_pose()), "gripper_command": self.robot.grip,
                                 "gripper_width_m": self.robot.gripper_width(), "grasped": self.robot.grasped(),
                                 "base_pose": b["pose"], "base_xy_yaw": [b["x"], b["y"], b["yaw"]]}, cameras, width, height)

    def _go_to_pose(self, pose: dict, arm_id: int = 0, max_steps: int = 150, pos_tol: float = 0.01, rot_tol: float = 0.1,
                    max_speed: float = 1.0, raise_on_fail: bool = False) -> dict:
        """Move the grip site to a world pose. max_speed in (0, 1] scales the per-step command (1 = 5 cm / 0.5 rad per
        step). Returns reached + errors; raise_on_fail=True raises a ToolError when the tolerance is not met."""
        target, speed = from_se3(pose), float(np.clip(max_speed, 0.01, 1.0))
        ok, errs, k = self.reach({0: target}, lambda: self.step(self.robot.action(target, speed=speed)), max_steps,
                                 pos_tol, rot_tol)
        return self.reach_result(ok, errs[0], k, max_steps, raise_on_fail)

    def _move_linear(self, direction: list, distance: float, arm_id: int = 0, speed: float = 0.006,
                     stop_when: dict | None = None, max_steps: int = 200) -> dict:
        """Move the grip-site goal along a world direction by `distance` m at `speed` m per step (lift, lower, push);
        stop_when = a sim.evaluate_condition condition that ends the motion early when it holds."""
        return self.sweep(self.robot.goal.copy(), direction, distance, speed,
                          lambda goal: self.step(self.robot.action(goal)), stop_when, max_steps)

    def _set_goal(self, pose: dict, arm_id: int = 0) -> dict:
        """Set the grip-site goal without waiting (it moves during the following steps of any tool)."""
        self.robot.goal = from_se3(pose)
        return {"ok": True}

    def _set_gripper(self, command: float = -1.0, settle_steps: int = 1) -> dict:
        """A gripper command in [-1 (open), 1 (close)], holding the arm's goal for settle_steps."""
        for _ in range(max(1, int(settle_steps))):
            self.step(self.robot.action(grip=np.clip(command, -1.0, 1.0)))
        return {"gripper_command": self.robot.grip, "gripper_width_m": self.robot.gripper_width(),
                "grasped": self.robot.grasped()}

    def _open_gripper(self, arm_id: int = 0, settle_steps: int = 10) -> dict:
        """Open the gripper, holding the arm's goal for settle_steps."""
        return self._set_gripper(self.robot.OPEN, settle_steps)

    def _close_gripper(self, arm_id: int = 0, settle_steps: int = 15, fraction: float = 0.0) -> dict:
        """Close the gripper until it meets the object, holding the arm's goal for settle_steps; returns the finger opening
        and whether both pads touch the target object. A `fraction` (GaP's remaining opening) of 0.5 or more opens it."""
        return self._set_gripper(self.robot.CLOSE if fraction < 0.5 else self.robot.OPEN, settle_steps)

    def _wait(self, steps: int = 10) -> dict:
        for _ in range(max(1, int(steps))):
            self.step(self.robot.action())
        return {"t": self.t}

    def _get_base_pose(self) -> dict:
        """The mobile base's world pose, its (x, y, yaw) and the base / torso joint positions."""
        return {**self._base(), "joints": self.robot.base_joints()}

    def _move_base(self, x: float | None = None, y: float | None = None, yaw: float | None = None, forward: float = 0.0,
                   side: float = 0.0, turn: float = 0.0, max_steps: int = 200, pos_tol: float = 0.01,
                   yaw_tol: float = 0.02, speed: float = 1.0) -> dict:
        """Drive the mobile base to a world pose (x, y in m, yaw in rad; any left out keeps its current value) or, with
        forward / side / turn, by an offset in the base's own frame (forward along its heading, side to its left, turn
        counter-clockwise). Closed loop on the base pose, `speed` in (0, 1] scales the velocities; the arm keeps its pose
        relative to the base. Stops early when something blocks the base (`blocked`, with the bodies the robot touches in
        `blocked_by`). Returns reached and the remaining errors."""
        start, speed = self._base(), float(np.clip(speed, BASE_MIN, 1.0))
        c, s = np.cos(start["yaw"]), np.sin(start["yaw"])
        goal_x = start["x"] + forward * c - side * s if x is None else float(x)
        goal_y = start["y"] + forward * s + side * c if y is None else float(y)
        goal_yaw = wrapped(start["yaw"] + turn if yaw is None else float(yaw))

        def error():
            B = self.robot.base_pose()
            return B, np.array([goal_x - B[0, 3], goal_y - B[1, 3]]), wrapped(goal_yaw - yaw_of(B))
        k, ok, blocked_by, path = 0, False, None, []
        for k in range(1, int(max_steps) + 1):
            B, e, e_yaw = error()
            ok = bool(np.linalg.norm(e) < pos_tol and abs(e_yaw) < yaw_tol)
            if ok:
                break
            path.append((B[:2, 3].copy(), yaw_of(B)))
            if len(path) > STALL_STEPS:
                (p0, a0), (p1, a1) = path[-1 - STALL_STEPS], path[-1]
                if np.linalg.norm(p1 - p0) < STALL[0] * speed and abs(wrapped(a1 - a0)) < STALL[1] * speed:
                    blocked_by = sorted({c["other_body"] for c in self._get_contacts()["contacts"]})
                    break
            off = np.append(B[:2, :2].T @ e, e_yaw)
            v = BASE_GAIN * off
            small = (np.abs(off) > np.array([pos_tol, pos_tol, yaw_tol]) / 2) & (np.abs(v) < BASE_MIN)
            self.step(self.robot.base_action(np.clip(np.where(small, np.sign(v) * BASE_MIN, v), -speed, speed)))
        self._wait(BASE_SETTLE)
        self.robot.goal = self.hand_pose()
        B, e, e_yaw = error()
        return {"reached": ok, "pos_err_m": float(np.linalg.norm(e)), "yaw_err_rad": abs(e_yaw), "steps": k,
                "blocked": blocked_by is not None, "blocked_by": blocked_by or [],
                "base_xy_yaw": [float(B[0, 3]), float(B[1, 3]), yaw_of(B)]}

    def _describe_robot(self) -> dict:
        return {"robot": "PandaOmron (Panda arm, parallel gripper, Omron mobile base, torso lift)",
                "action": "[arm delta position (3) and rotation (3) in the arm-base frame, gripper (+1 close / -1 open), "
                          "base velocity (forward, left, counter-clockwise), torso, mode (+1 base / -1 arm)]",
                "arm_frame": to_se3(self.robot.arm_frame()), "pos_scale_m": self.robot.POS_SCALE,
                "rot_scale_rad": self.robot.ROT_SCALE}

    # ---- sim.*
    def sim_tools(self) -> dict:
        return {**super().sim_tools(), "sim.get_contacts": (
            self._get_contacts, "Active contacts between the robot and anything else (robot body, other body, distance).")}

    def entities(self) -> dict:
        return S.entities(self.env)

    def scene(self) -> dict:
        return S.scene(self.env, self.robot)

    def hand_pose(self, arm_id=0):
        return self.robot.hand_pose()

    def geoms(self, name) -> set:
        return self.robot.geoms(name) if name in ("gripper", "robot") else super().geoms(name)

    def point(self, name):
        return super().point(0 if name == "gripper" else name)

    def features(self) -> dict:
        sc = self.scene()
        low, high = sc["obj_aabb_lo"], sc["obj_aabb_hi"]
        return {"sink_basin": {"pose": to_se3(pose(sc["sink_center"], sc["sink_R"])), "half_extents_m": vec(sc["sink_half"]),
                               "top_z": sc["sink_top_z"], "bottom_z": float(sc["sink_center"][2] - sc["sink_half"][2])},
                "counter_top": {"z": sc["counter_top_z"], "center": vec(sc["counter_center"]),
                                "half_extents_m": vec(sc["counter_half"])},
                "obj_box": {"center": vec((low + high) / 2), "half_extents_m": vec((high - low) / 2),
                            "top_z": float(high[2]), "bottom_z": float(low[2])}}

    def _list_objects(self) -> dict:
        sc = self.scene()
        return {**super()._list_objects(),
                "target": {"name": "obj", "category": sc["obj_category"], "instance": sc["obj_instance"]}}

    def _get_object_obb(self, object_name: str) -> dict:
        """Oriented box of an entity's collision geometry, in its body frame (half extents), and its world box."""
        out = super()._get_object_obb(object_name)
        if "obb" in out:
            low, high = S.world_box(self.env, self.body(object_name))
            out["world_aabb"] = {"lo": vec(low), "hi": vec(high)}
        return out

    def _get_contacts(self) -> dict:
        return {"contacts": [{"robot_body": a, "other_body": b, "dist": d}
                             for a, b, _, d, _ in sim.contacts(self.env, self.robot.geoms("robot"))]}

    def condition(self, c, sc):
        if "grasped" in c:
            return sc["grasped"], sc["gripper_width_m"]
        if "in_sink" in c:
            return sc["obj_in_sink"], None
        if "above" in c:   # the entity's lowest point, over the counter top by `by_m` or over the height `z`
            u = c["above"]
            z = float(S.world_box(self.env, self.body(u["name"]))[0][2])
            return z > float(u.get("z", sc["counter_top_z"] + float(u.get("by_m", 0.0)))), z
