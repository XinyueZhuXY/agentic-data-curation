"""GaP connector of the DexMimicGen environments: two arms (arm_id 0 = right hand, 1 = left hand) with dexterous hands.
The robot's motion and the scene state are in skills.py, the shared `sim.*` and camera tools in benchmarks/gap_common."""
from __future__ import annotations

import numpy as np

from benchmarks.dexmimicgen import skills as S
from benchmarks.gap_common import sim_state as sim
from benchmarks.gap_common.connector import Connector
from benchmarks.gap_common.geometry import from_se3, pose, to_se3, vec


class DexMimicGenConnector(Connector):
    POWER = "power"   # the shape robot.close_gripper closes into by default

    def __init__(self, env, stepper=None, seed=None):
        self.robot = self.make_robot(env)
        super().__init__(env, stepper, seed)

    def make_robot(self, env):
        return S.ROBOTS[env.task](env)

    def start_motion(self):
        self.robot.start()

    def move(self, goals=None, hands=None, steps=1):
        """Command the goals {arm: pose} and hand commands {arm: six numbers}, then hold them: `steps` control steps."""
        self.step(self.robot.action(goals, hands))
        for _ in range(int(steps) - 1):
            self.step(self.robot.action())

    # ---- robot.*
    def robot_tools(self) -> dict:
        return {
            "robot.get_ee_pose": (self._get_ee_pose, "World pose of a hand's grip site (arm_id 0 right, 1 left)."),
            "robot.get_observation": (
                self.get_observation, "Both hands' grip-site poses and hand commands, the step count; cameras='all' or a "
                                      "list of names adds one frame per camera (as robot.get_camera_frame)."),
            "robot.go_to_pose": (
                self._go_to_pose, "Move one hand's grip site to a world pose; returns reached and errors."),
            "robot.go_to_poses": (self._go_to_poses, "Move both hands to world poses at once ({arm_id: pose})."),
            "robot.move_linear": (
                self._move_linear, "Move a hand along a world direction (pull/push/lift), optional stop condition."),
            "robot.set_goal": (
                self._set_goal, "Set a hand's goal pose without waiting (it moves during later steps)."),
            "robot.set_hand": (
                self._set_hand, "Command a named hand shape (robot.describe_hand) with a closure, or six joint targets."),
            "robot.open_gripper": (self._open_gripper, "Open a hand."),
            "robot.close_gripper": (
                self._close_gripper, f"Close a hand into a shape (default {self.POWER}); fraction = remaining opening."),
            "robot.wait": (self._wait, "Hold the current goals and hand commands for N control steps."),
            "robot.describe_hand": (
                self._describe_hand, "The hand's joint order, named shapes and the motion backend."),
        }

    def _get_ee_pose(self, arm_id: int = 0) -> dict:
        return {"pose": to_se3(self.hand_pose(int(arm_id))), "arm_id": int(arm_id)}

    def get_observation(self, cameras=None, width: int = 512, height: int = 512) -> dict:
        out = {}
        for a in (S.RIGHT, S.LEFT):
            out[f"ee_pose_{a}"] = to_se3(self.hand_pose(a))
            out[f"hand_command_{a}"] = vec(self.robot.hands[a])
        return self.observation(out, cameras, width, height)

    def _go_to_pose(self, pose: dict, arm_id: int = 0, max_steps: int = 150, pos_tol: float = 0.01,
                    rot_tol: float = 0.1, raise_on_fail: bool = False) -> dict:
        """Move one hand's grip site to a world pose (the other hand holds its goal). Returns reached + errors;
        raise_on_fail=True raises a ToolError when the tolerance is not met within max_steps."""
        a = int(arm_id)
        targets = {a: from_se3(pose)}
        ok, errs, k = self.reach(targets, lambda: self.move(targets), max_steps, pos_tol, rot_tol)
        return self.reach_result(ok, errs[a], k, max_steps, raise_on_fail)

    def _go_to_poses(self, poses: dict, max_steps: int = 150, pos_tol: float = 0.01, rot_tol: float = 0.1) -> dict:
        """Move both hands at once: poses = {"0": pose, "1": pose} (keys are arm ids)."""
        targets = {int(k): from_se3(v) for k, v in poses.items()}
        ok, errs, k = self.reach(targets, lambda: self.move(targets), max_steps, pos_tol, rot_tol)
        return {"reached": ok, "pos_err_m": {str(a): e[0] for a, e in errs.items()}, "steps": k}

    def _move_linear(self, direction: list, distance: float, arm_id: int = 0, speed: float = 0.006,
                     stop_when: dict | None = None, max_steps: int = 200) -> dict:
        """Move a hand's goal along a world direction by `distance` m at `speed` m per step (pull, push, lift, lower);
        stop_when = a sim.evaluate_condition condition that ends the motion early when it holds."""
        a = int(arm_id)
        return self.sweep(self.robot.goal[a].copy(), direction, distance, speed, lambda g: self.move({a: g}),
                          stop_when, max_steps)

    def _set_goal(self, pose: dict, arm_id: int = 0) -> dict:
        """Set a hand's goal pose without waiting (it moves during the following steps of any tool)."""
        self.robot.goal[int(arm_id)] = from_se3(pose)
        return {"ok": True}

    def _set_hand(self, shape: str = "open", closure: float = 1.0, arm_id: int = 0, settle_steps: int = 15,
                  joints: list | None = None) -> dict:
        """Command a hand: a named shape scaled by closure in [0, 1], or six joint targets in radians [pinky, ring,
        middle, index, thumb_bend, thumb_rotation]; holds the arms for settle_steps."""
        h = np.asarray(joints, float) if joints is not None else self.robot.shape(shape, closure)
        self.move(hands={int(arm_id): h}, steps=max(1, int(settle_steps)))
        return {"hand_command": vec(h), "arm_id": int(arm_id)}

    def _open_gripper(self, arm_id: int = 0, settle_steps: int = 15) -> dict:
        return self._set_hand("open", 1.0, arm_id, settle_steps)

    def _close_gripper(self, arm_id: int = 0, settle_steps: int = 15, shape: str | None = None,
                       fraction: float = 0.0) -> dict:
        """Close a hand into `shape`; fraction = remaining opening (1 open .. 0 fully closed), GaP's convention."""
        return self._set_hand(shape or self.POWER, 1.0 - float(np.clip(fraction, 0.0, 1.0)), arm_id, settle_steps)

    def _wait(self, steps: int = 10) -> dict:
        self.move(steps=max(1, int(steps)))
        return {"t": self.t}

    def _describe_hand(self, arm_id: int = 0) -> dict:
        return {"arm_id": int(arm_id), "joint_order": S.JOINTS, "motion": self.robot.MOTION,
                "shapes": {k: vec(v) for k, v in self.robot.SHAPES.items()}}

    # ---- sim.*
    def entities(self) -> dict:
        return S.entities(self.env)

    def scene(self) -> dict:
        return S.scene(self.env, self.robot)

    def hand_pose(self, arm_id=0):
        return self.robot.hand_pose(arm_id)

    def geoms(self, name) -> set:
        if str(name).isdigit():
            return sim.body_geom_ids(self.env, self.robot.gripper(int(name)).root_body)
        return super().geoms(name)

    def features(self) -> dict:
        sc = self.scene()
        if self.env.task == "drawer_cleanup":
            R = sc["drawer_link"][:3, :3]
            return {"drawer_handle": {"pose": to_se3(pose(sc["handle_center"], R)), "axis": vec(sc["handle_axis"]),
                                      "half_length_m": sc["handle_half_length"], "radius_m": 0.01,
                                      "open_direction": vec(sc["pull_dir"])},
                    "drawer_floor": {"pose": to_se3(pose(sc["drawer_inside"], R)),
                                     "inner_half_extents_xy_m": sc["drawer_inner_half"]}}
        return {"cup_rim": {"pose": to_se3(sc["cup"]), "axis": vec(sc["cup"][:3, 2])},
                "bowl_center": {"pose": to_se3(sc["bowl"])}, "pad_center": {"pose": to_se3(sc["pad"])}}

    def _get_articulation(self, articulation_name: str = "drawer") -> dict:
        if self.env.task != "drawer_cleanup" or articulation_name != "drawer":
            return super()._get_articulation()
        sc = self.scene()
        q = sc["drawer_q"]
        return {"name": "drawer", "kind": "prismatic", "position_m": q, "limits_m": [-1.0, 0.0],
                "closed_above_m": -0.01, "open_at_m": sc["drawer_q_open"], "open_direction": vec(sc["pull_dir"]),
                "progress_open": float(np.clip(q / sc["drawer_q_open"], 0.0, 1.0))}

    def condition(self, c, sc):
        if "articulation" in c:
            a, q = c["articulation"], sc["drawer_q"]
            return ("below" not in a or q < a["below"]) and ("above" not in a or q > a["above"]), q
