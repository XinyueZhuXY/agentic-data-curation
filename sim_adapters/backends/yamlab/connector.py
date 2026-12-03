"""GaP connector for SimScale PutPotOnCooktop (Isaac Sim 5.1 / Isaac Lab, bimanual YAM), vision profile.

Every motion tool emits frames of the policy's own action space: one frame = one env.step with an absolute 14-D
target [left arm 6 joints, left finger, right arm 6 joints, right finger] at 30 Hz, so a graph's episode is a
trajectory the policy could have produced and its recording is in the official data format.

Arms: arm_id 0 = left (base at y = +0.305), 1 = right (y = -0.305); both bases at x = 0.2525, z = 0.76, facing +x.
Poses are world-frame Se3Pose dicts (wxyz) or [x, y, z, qw, qx, qy, qz]. The pose motion tools take and
`robot.get_ee_pose` reports is the arm's TOOL frame: link_6's orientation, origin at the midpoint between the two
open finger tips (TCP_OFFSET in link_6 coordinates, kin.finger_tip_offset). Grippers: a fraction 1 = open
(finger joint -0.0475 m) .. 0 = closed (0.0); the env clamps a closing command once a grasp is detected.

Arm motion: YAM kinematics from SimScale's robot USD (kin.py: FK + damped-least-squares IK with the USD's joint
limits). There is no collision checker: `robot.go_to_pose` interpolates in joint space from the current joints to an
IK solution (smooth cosine time law, peak `max_joint_step` rad per frame); `robot.move_linear` moves the tool frame
along a straight line (IK per frame). A failed IK raises an error and nothing moves.

Observation: cameras top (fixed above the table, looking down), left_wrist, right_wrist (on the wrists), 320x240 --
the policy's own images -- with metric depth (distance to the image plane), OpenCV intrinsics and the
camera-to-world pose in OpenCV axes; both arms' joints, finger opening and tool pose. No sim.* tool is registered
under the vision profile. Isaac Sim is driven from the main thread: tool calls from GaP's worker threads are queued
and executed by `serve`.
"""
from __future__ import annotations

import concurrent.futures
import functools
import queue
import threading
from typing import Any

import numpy as np

from gap_core.errors import ToolError
from gap_core.types import make_pose

from . import kin
from .episode import ARMS, CAMERAS, Episode

DEFAULT_JOINT_STEP = 0.03          # rad per frame at the peak of the time law (0.9 rad/s at 30 Hz)
MAX_JOINT_STEP = 0.08
GRIP_STEP = 0.05                   # fraction per frame (official data: 0.00237 m = 0.05 per frame, 20 frames)
TCP_OFFSET = kin.finger_tip_offset(kin.FINGER_OPEN)


def _arm(arm_id: Any) -> str:
    if isinstance(arm_id, str) and arm_id in ARMS:
        return arm_id
    try:
        return ARMS[int(arm_id)]
    except (ValueError, IndexError, TypeError):
        raise ToolError("robot", f"arm_id must be 0 (left) or 1 (right), got {arm_id!r}") from None


def _pose_list(pose: Any, tool: str) -> list[float]:
    if pose is None:
        raise ToolError(tool, "pose required")
    if isinstance(pose, dict) and "pose" in pose and "position" not in pose:
        pose = pose["pose"]
    if isinstance(pose, dict):
        p, r = pose.get("position") or {}, pose.get("rotation") or {}
        try:
            values = [p["x"], p["y"], p["z"], r["w"], r["x"], r["y"], r["z"]]
        except KeyError as exc:
            raise ToolError(tool, f"pose needs position x,y,z and rotation w,x,y,z ({exc})") from None
    else:
        values = list(np.asarray(pose, dtype=np.float64).reshape(-1))
    if len(values) != 7 or not np.all(np.isfinite(values)):
        raise ToolError(tool, f"pose must be 7 finite numbers [x,y,z,qw,qx,qy,qz], got {values}")
    q = np.asarray(values[3:], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-6:
        raise ToolError(tool, "rotation quaternion has zero norm")
    return [float(v) for v in values[:3]] + [float(v) for v in q / n]


def _T(values) -> np.ndarray:
    return kin.tf(values[:3], values[3:7])


def _pose_of(T: np.ndarray) -> dict:
    return make_pose([float(v) for v in T[:3, 3]], [float(v) for v in kin.mat_to_quat(T[:3, :3])])


def retime(path: np.ndarray, max_step: float) -> np.ndarray:
    """Joint path (N, 6) -> frame targets: arc length = max |joint change|, cosine time law, peak `max_step` rad per
    frame. The first waypoint (the current joints) is dropped."""
    path = np.asarray(path, float)
    if len(path) < 2:
        return path[-1:]
    seg = np.abs(np.diff(path, axis=0)).max(1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 1e-6:
        return path[-1:]
    n = max(2, int(np.ceil(s[-1] * np.pi / 2 / max_step)))
    u = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n + 1))[1:]
    return np.stack([np.interp(u * s[-1], s, path[:, j]) for j in range(path.shape[1])], 1)


class YamConnector:
    def __init__(self, episode: Episode, cameras: tuple[str, ...] = CAMERAS):
        self.episode = episode
        self.camera_names = tuple(c for c in cameras if c in CAMERAS)
        self._lock = threading.RLock()
        self._calls: queue.Queue = queue.Queue()
        self._tool_registry = None
        self.plan_failures = 0

    # ------------------------------------------------------------------ plumbing
    @property
    def tool_registry(self):
        if self._tool_registry is None:
            from gap_core.tools import ToolRegistry
            reg = ToolRegistry()
            self._register(reg)
            self._tool_registry = reg
        return self._tool_registry

    def _locked(self, fn):
        @functools.wraps(fn)
        def call(*a, **k):
            if threading.current_thread() is threading.main_thread():
                with self._lock:
                    return fn(*a, **k)
            future: concurrent.futures.Future = concurrent.futures.Future()
            self._calls.put((fn, a, k, future))
            return future.result()
        return call

    def serve(self, worker: threading.Thread, poll_s: float = 0.02) -> None:
        while worker.is_alive() or not self._calls.empty():
            try:
                fn, a, k, future = self._calls.get(timeout=poll_s)
            except queue.Empty:
                continue
            if not future.set_running_or_notify_cancel():
                continue
            try:
                with self._lock:
                    future.set_result(fn(*a, **k))
            except BaseException as exc:  # noqa: BLE001
                future.set_exception(exc)

    def _register(self, reg) -> None:
        def rc(name, fn, summary, tags=()):
            reg.register_callable(name, self._locked(fn), summary=summary, tags=tags)
        rc("robot.get_observation", self.observe,
           "The three cameras (top, left_wrist, right_wrist; 320x240 RGB, metric depth, OpenCV intrinsics, "
           "camera-to-world pose in OpenCV axes) and both arms (joints, finger opening, tool pose).")
        rc("robot.get_camera_pose", self.get_camera_pose, "One camera's camera-to-world pose (OpenCV axes).")
        rc("robot.get_ee_pose", self.get_ee_pose, "An arm's tool pose (the frame motion tools take), world.")
        rc("robot.get_gripper_state", self.get_gripper_state,
           "An arm's gripper: commanded fraction (1 open .. 0 closed), measured finger opening, finger tip positions.")
        rc("robot.get_joint_state", self.get_joint_state, "An arm's 6 joint angles and the joint limits.")
        rc("robot.describe_arm", self.describe_arm, "Joints, limits, base pose, start pose and frames of one arm.")
        rc("robot.describe_gripper", self.describe_gripper, "Gripper geometry, command range and speed.")
        rc("robot.describe_workspace", self.describe_workspace, "Table, arm bases, cameras, frame rate and limit.")
        rc("robot.get_frame_count", self.get_frame_count, "Frames used so far and the episode's frame limit.")
        rc("robot.plan_to_pose", self.plan_to_pose,
           "Check whether an arm can reach a tool pose (IK from the current joints); nothing moves.",
           tags=("planning",))
        rc("robot.solve_ik", self.solve_ik, "IK for a tool pose (joint angles), seeded at the current joints; "
           "nothing moves.", tags=("planning",))
        rc("robot.go_to_pose", self.go_to_pose,
           "Move one arm to a tool pose along a joint-space path (no collision check; the other arm holds).",
           tags=("sim_step",))
        rc("robot.move_arms", self.move_arms,
           "Move both arms in one motion: each arm gets a tool pose (joint-space path), a gripper fraction, or "
           "nothing; both start and finish together.", tags=("sim_step",))
        rc("robot.move_linear", self.move_linear,
           "Move one arm's tool frame along a straight line to a pose (IK per frame; approach / lift / retreat).",
           tags=("sim_step",))
        rc("robot.move_linear_both", self.move_linear_both,
           "Move both arms' tool frames along straight lines at the same time (e.g. a two-handed lift or carry).",
           tags=("sim_step",))
        rc("robot.move_to_joints", self.move_to_joints,
           "Move one arm to 6 joint angles along a straight joint-space path (no collision check).", tags=("sim_step",))
        rc("robot.go_home", self.go_home,
           "Move one arm (or both: arm_id 'both') back to its start joints (joint-space path).", tags=("sim_step",))
        rc("robot.set_grip", self.set_grip, "Drive one gripper to a fraction (1 open .. 0 closed).", tags=("sim_step",))
        rc("robot.set_grips", self.set_grips, "Drive both grippers to fractions at the same time.", tags=("sim_step",))
        rc("robot.open_gripper", self.open_gripper, "Open one gripper (fraction 1 by default).", tags=("sim_step",))
        rc("robot.close_gripper", self.close_gripper, "Close one gripper (fraction 0 by default).", tags=("sim_step",))
        rc("robot.wait_steps", self.wait_steps, "Hold both arms and grippers for a number of frames.",
           tags=("sim_step",))
        from . import privileged as _priv
        _priv.register(self, rc)

    # ------------------------------------------------------------------ observation
    # Named `observe`, not `get_observation`: gap.execute would poll an attribute of that name from its own thread.
    def observe(self) -> dict:
        obs = self.episode.observe()
        cams = []
        for name in self.camera_names:
            d = obs[name]
            T = d["pose_mat"]
            cams.append({"name": name, "rgb": np.ascontiguousarray(d["rgb"], dtype=np.uint8),
                         "depth": d["depth"], "intrinsics": d["intrinsics"], "pose": _pose_of(T), "pose_mat": T})
        return {"cameras": cams, "arms": [self._arm_state(a) for a in ARMS],
                "frames": int(self.episode.frames), "frame_limit": int(self.episode.horizon)}

    def _tool_T(self, arm: str) -> np.ndarray:
        return self.episode.ee_T(arm) @ kin.tf(TCP_OFFSET, (1, 0, 0, 0))

    def _arm_state(self, arm: str) -> dict:
        ep = self.episode
        return {"arm": arm, "joint_state": {"positions": ep.joints(arm)},
                "gripper_fraction": self._frac(ep.finger_cmd[arm]), "finger_opening": self._frac(ep.finger(arm)),
                "ee_pose": _pose_of(self._tool_T(arm))}

    @staticmethod
    def _frac(finger: float) -> float:
        return float(np.clip(finger / kin.FINGER_OPEN, 0.0, 1.0))

    @staticmethod
    def _finger(frac: float) -> float:
        return float(np.clip(frac, 0.0, 1.0)) * kin.FINGER_OPEN

    def get_camera_pose(self, camera_name: str) -> dict:
        if camera_name not in self.camera_names:
            raise ToolError("robot.get_camera_pose", f"unknown camera {camera_name!r}; cameras: {self.camera_names}")
        T = self.episode.observe()[camera_name]["pose_mat"]
        return {"pose": _pose_of(T), "pose_mat": T}

    def get_ee_pose(self, arm_id: int = 0) -> dict:
        return {"pose": _pose_of(self._tool_T(_arm(arm_id)))}

    def get_gripper_state(self, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        ep = self.episode
        q = ep.finger(arm)
        L6 = ep.ee_T(arm)
        tips = {}
        for k in ("left_finger", "right_finger"):
            A, B = kin._F[k]
            tips[k] = [float(v) for v in (L6 @ A @ kin._tx(q) @ B @ np.r_[kin.FINGER_TIP[k], 1.0])[:3]]
        return {"fraction": self._frac(ep.finger_cmd[arm]), "measured_fraction": self._frac(q),
                "finger_joint_m": float(q), "finger_tip_positions": tips,
                "tip_gap_m": float(np.linalg.norm(np.subtract(tips["left_finger"], tips["right_finger"])))}

    def get_joint_state(self, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        return {"arm_id": ARMS.index(arm), "arm": arm, "names": [f"joint{i}" for i in range(1, 7)],
                "positions": [float(v) for v in self.episode.joints(arm)], "limits": kin.LIMITS.tolist(),
                "start_positions": [float(v) for v in self.episode.start_joints[arm]],
                "gripper_fraction": self._frac(self.episode.finger_cmd[arm])}

    def describe_arm(self, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        B = self.episode.bases[arm]
        return {"arm_id": ARMS.index(arm), "arm": arm, "model": "I2RT YAM (6 joints + parallel gripper)",
                "joint_names": [f"joint{i}" for i in range(1, 7)], "joint_limits": kin.LIMITS.tolist(),
                "base_pose": _pose_of(B), "start_joints": [float(v) for v in self.episode.start_joints[arm]],
                "tool_frame": ("link_6 orientation with its origin moved to the midpoint between the open finger tips "
                               f"(offset {np.round(TCP_OFFSET, 4).tolist()} m in link_6 axes). Use robot.get_ee_pose "
                               "at the start to see how its axes point in the world."),
                "kinematics": "SimScale robot USD joint chain (FK/IK in numpy); no collision checker"}

    def describe_gripper(self, arm_id: int = 0) -> dict:
        return {"type": "YAM parallel jaw (two prismatic fingers, mirrored)", "fraction": "1 open .. 0 closed",
                "finger_joint_range_m": [kin.FINGER_OPEN, kin.FINGER_CLOSED],
                "speed": f"a gripper command ramps by {GRIP_STEP} per frame",
                "grasp_clamp": "once the env detects a grasp, a further closing command is clamped to the measured "
                               "finger position + 0.0075 (so the fingers do not crush the object)"}

    def describe_workspace(self) -> dict:
        return {"frame": "world: z up, table top z = 0.7517 m, robots at x = 0.2525 facing +x; left arm y = +0.305, "
                         "right arm y = -0.305",
                "arm_bases": {a: self.describe_arm(i)["base_pose"] for i, a in enumerate(ARMS)},
                "cameras": list(self.camera_names), "camera_size": [320, 240], "frame_rate_hz": 30,
                "frame_limit": int(self.episode.horizon)}

    def get_frame_count(self) -> dict:
        return {"frames": int(self.episode.frames), "frame_limit": int(self.episode.horizon),
                "task_complete": bool(self.episode.success()), "episode_over": bool(self.episode.done)}

    # ------------------------------------------------------------------ motion helpers
    def _check(self, tool: str) -> None:
        if self.episode.done:
            raise ToolError(tool, f"episode over ({self.episode.frames}/{self.episode.horizon} frames, "
                                  f"success={self.episode.success()}); nothing moves any more")

    def _run(self, tool: str, targets: dict, grips: dict | None = None, hold_end: int = 0) -> dict:
        """Execute per-arm frame target arrays (None = hold) together; grippers ramp at GRIP_STEP per frame."""
        self._check(tool)
        ep = self.episode
        before = ep.frames
        grips = grips or {}
        hold = {a: np.asarray(ep.last_action[0:6] if a == "left" else ep.last_action[7:13], float) for a in ARMS}
        g = {a: self._frac(ep.finger_cmd[a]) for a in ARMS}
        n = max([len(v) for v in targets.values() if v is not None] + [0])
        for a in ARMS:
            if grips.get(a) is not None:
                n = max(n, int(np.ceil(abs(float(grips[a]) - g[a]) / GRIP_STEP - 1e-9)))
        n += hold_end
        for i in range(n):
            if ep.done:
                break
            q = {}
            for a in ARMS:
                tr = targets.get(a)
                q[a] = hold[a] if tr is None or len(tr) == 0 else tr[min(i, len(tr) - 1)]
                if grips.get(a) is not None:
                    goal = float(np.clip(grips[a], 0.0, 1.0))
                    g[a] = goal if abs(goal - g[a]) <= GRIP_STEP else g[a] + GRIP_STEP * np.sign(goal - g[a])
            ep.step(np.r_[q["left"], [self._finger(g["left"])], q["right"], [self._finger(g["right"])]])
        out = {"status": "task_complete" if ep.success() else ("episode_over" if ep.done else "ok"),
               "frames": int(ep.frames - before), "frames_total": int(ep.frames), "frame_limit": int(ep.horizon)}
        if not ep.done:
            out["ee_pose"] = {a: self.get_ee_pose(i)["pose"] for i, a in enumerate(ARMS)}
        return out

    def _ik(self, arm: str, target: list[float] | np.ndarray, seed: np.ndarray, tool: str,
            max_jump: float | None = None) -> np.ndarray:
        T = _T(target) if not isinstance(target, np.ndarray) or target.shape != (4, 4) else target
        q, ok, pe, re = kin.ik(T, seed, self.episode.bases[arm], TCP_OFFSET)
        if not ok:
            self.plan_failures += 1
            raise ToolError(tool, f"no IK solution for the {arm} arm at {np.round(T[:3, 3], 4).tolist()} (best: "
                                  f"{pe * 1000:.1f} mm, {np.degrees(re):.1f} deg off; nothing moved)")
        if max_jump is not None and np.abs(q - seed).max() > max_jump:
            raise ToolError(tool, f"IK jumps {np.abs(q - seed).max():.2f} rad between frames: the path passes a "
                                  "singularity or a joint limit (nothing moved)")
        return q

    def _current(self, arm: str) -> np.ndarray:
        a = self.episode.last_action
        return np.asarray(a[0:6] if arm == "left" else a[7:13], float)

    # ------------------------------------------------------------------ motion tools
    def plan_to_pose(self, pose: Any, arm_id: int = 0, max_joint_step: float = DEFAULT_JOINT_STEP) -> dict:
        arm = _arm(arm_id)
        try:
            q = self._ik(arm, _pose_list(pose, "robot.plan_to_pose"), self._current(arm), "robot.plan_to_pose")
        except ToolError as exc:
            return {"reachable": False, "reason": str(exc)}
        path = retime(np.vstack([self._current(arm), q]), _step(max_joint_step, "robot.plan_to_pose"))
        return {"reachable": True, "frames_estimate": int(len(path)), "final_joints": [float(v) for v in q]}

    def solve_ik(self, pose: Any, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        try:
            q = self._ik(arm, _pose_list(pose, "robot.solve_ik"), self._current(arm), "robot.solve_ik")
        except ToolError as exc:
            return {"reachable": False, "reason": str(exc)}
        return {"reachable": True, "joints": [float(v) for v in q]}

    def go_to_pose(self, pose: Any, arm_id: int = 0, max_joint_step: float = DEFAULT_JOINT_STEP,
                   settle_frames: int = 2) -> dict:
        tool = "robot.go_to_pose"
        self._check(tool)
        arm = _arm(arm_id)
        q = self._ik(arm, _pose_list(pose, tool), self._current(arm), tool)
        path = retime(np.vstack([self._current(arm), q]), _step(max_joint_step, tool))
        return self._run(tool, {arm: path}, hold_end=int(settle_frames))

    def move_arms(self, left_pose: Any = None, right_pose: Any = None, left_gripper: float | None = None,
                  right_gripper: float | None = None, max_joint_step: float = DEFAULT_JOINT_STEP,
                  settle_frames: int = 2) -> dict:
        tool = "robot.move_arms"
        self._check(tool)
        step = _step(max_joint_step, tool)
        goals = {}
        for arm, pose in (("left", left_pose), ("right", right_pose)):
            if pose is not None:
                goals[arm] = self._ik(arm, _pose_list(pose, tool), self._current(arm), tool)
        targets: dict[str, np.ndarray | None] = {"left": None, "right": None}
        if goals:      # one shared time law: both arms start and finish together
            span = max(np.abs(goals[a] - self._current(a)).max() for a in goals)
            n = max(2, int(np.ceil(span * np.pi / 2 / step))) if span > 1e-6 else 1
            u = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n + 1))[1:]
            for a, qg in goals.items():
                q0 = self._current(a)
                targets[a] = q0[None] + u[:, None] * (qg - q0)[None]
        grips = {"left": left_gripper, "right": right_gripper}
        if not goals and all(v is None for v in grips.values()):
            raise ToolError(tool, "nothing to do")
        return self._run(tool, targets, grips, hold_end=int(settle_frames))

    def _line(self, arm: str, target: np.ndarray, speed_mps: float, tool: str, n: int | None = None) -> np.ndarray:
        start = self._tool_T(arm)
        T1 = _T(target)
        dist = float(np.linalg.norm(T1[:3, 3] - start[:3, 3]))
        ang = float(np.degrees(np.linalg.norm(kin.pose_error(start, T1)[3:])))
        if n is None:
            n = max(2, int(np.ceil(max(dist / (speed_mps / 30.0) * np.pi / 2, ang / 2.0))))
        q0 = kin.mat_to_quat(start[:3, :3])
        q1 = kin.mat_to_quat(T1[:3, :3])
        if np.dot(q0, q1) < 0:
            q1 = -q1
        qs, seed = [], self._current(arm)
        for k in range(1, n + 1):
            u = 0.5 - 0.5 * np.cos(np.pi * k / n)
            om = np.arccos(np.clip(np.dot(q0, q1), -1, 1))
            q = q0 if om < 1e-6 else (np.sin((1 - u) * om) * q0 + np.sin(u * om) * q1) / np.sin(om)
            T = kin.tf(start[:3, 3] + u * (T1[:3, 3] - start[:3, 3]), q)
            sol = self._ik(arm, T, seed, tool, max_jump=0.3)
            qs.append(sol)
            seed = sol
        return np.asarray(qs)

    def move_linear(self, pose: Any, arm_id: int = 0, speed_mps: float = 0.1, settle_frames: int = 2) -> dict:
        tool = "robot.move_linear"
        self._check(tool)
        arm = _arm(arm_id)
        v = float(speed_mps)
        if not 0.01 <= v <= 0.5:
            raise ToolError(tool, "speed_mps must be within [0.01, 0.5]")
        path = self._line(arm, np.asarray(_pose_list(pose, tool)), v, tool)
        return self._run(tool, {arm: path}, hold_end=int(settle_frames))

    def move_linear_both(self, left_pose: Any, right_pose: Any, speed_mps: float = 0.1, settle_frames: int = 2) -> dict:
        tool = "robot.move_linear_both"
        self._check(tool)
        v = float(speed_mps)
        if not 0.01 <= v <= 0.5:
            raise ToolError(tool, "speed_mps must be within [0.01, 0.5]")
        goals = {"left": np.asarray(_pose_list(left_pose, tool)), "right": np.asarray(_pose_list(right_pose, tool))}
        n = 2
        for a, g in goals.items():
            s = self._tool_T(a)
            dist = float(np.linalg.norm(g[:3] - s[:3, 3]))
            ang = float(np.degrees(np.linalg.norm(kin.pose_error(s, _T(g))[3:])))
            n = max(n, int(np.ceil(max(dist / (v / 30.0) * np.pi / 2, ang / 2.0))))
        paths = {a: self._line(a, g, v, tool, n=n) for a, g in goals.items()}
        return self._run(tool, paths, hold_end=int(settle_frames))

    def move_to_joints(self, joint_config: Any, arm_id: int = 0, max_joint_step: float = DEFAULT_JOINT_STEP) -> dict:
        tool = "robot.move_to_joints"
        self._check(tool)
        arm = _arm(arm_id)
        if isinstance(joint_config, dict):
            joint_config = joint_config.get("positions")
        target = np.asarray(joint_config if joint_config is not None else [], dtype=np.float64).reshape(-1)
        if target.size != 6 or not np.all(np.isfinite(target)):
            raise ToolError(tool, "joint_config must be 6 finite joint angles (rad)")
        if np.any(target < kin.LIMITS[:, 0] - 1e-6) or np.any(target > kin.LIMITS[:, 1] + 1e-6):
            raise ToolError(tool, f"target outside the joint limits {kin.LIMITS.round(3).tolist()}")
        path = np.vstack([self._current(arm), target])
        return self._run(tool, {arm: retime(path, _step(max_joint_step, tool))}, hold_end=2)

    def go_home(self, arm_id: Any = "both", max_joint_step: float = DEFAULT_JOINT_STEP) -> dict:
        tool = "robot.go_home"
        self._check(tool)
        arms = ARMS if arm_id in ("both", None, -1) else (_arm(arm_id),)
        step = _step(max_joint_step, tool)
        targets = {a: (retime(np.vstack([self._current(a), self.episode.start_joints[a]]), step)
                       if a in arms else None) for a in ARMS}
        return self._run(tool, targets, hold_end=2)

    def set_grip(self, fraction: float, arm_id: int = 0, hold_frames: int = 3) -> dict:
        arm = _arm(arm_id)
        out = self._run("robot.set_grip", {"left": None, "right": None}, {arm: float(fraction)},
                        hold_end=int(hold_frames))
        if not self.episode.done:
            out.update(self.get_gripper_state(arm_id))
        return out

    def set_grips(self, left: float | None = None, right: float | None = None, hold_frames: int = 3) -> dict:
        if left is None and right is None:
            raise ToolError("robot.set_grips", "nothing to do")
        return self._run("robot.set_grips", {"left": None, "right": None}, {"left": left, "right": right},
                         hold_end=int(hold_frames))

    def open_gripper(self, arm_id: int = 0, fraction: float = 1.0) -> dict:
        return self.set_grip(fraction, arm_id)

    def close_gripper(self, arm_id: int = 0, fraction: float = 0.0) -> dict:
        return self.set_grip(fraction, arm_id)

    def wait_steps(self, frames: int = 1) -> dict:
        n = int(frames)
        if n < 1 or n > 300:
            raise ToolError("robot.wait_steps", "frames must be 1..300")
        return self._run("robot.wait_steps", {"left": None, "right": None}, hold_end=n)


def _step(value: float, tool: str) -> float:
    v = float(value)
    if not 0.005 <= v <= MAX_JOINT_STEP:
        raise ToolError(tool, f"max_joint_step must be within [0.005, {MAX_JOINT_STEP}] rad per frame")
    return v


def build(episode: Episode, cameras: tuple[str, ...] = CAMERAS) -> YamConnector:
    return YamConnector(episode, cameras=cameras)


__all__ = ["CAMERAS", "YamConnector", "build", "retime", "TCP_OFFSET"]
