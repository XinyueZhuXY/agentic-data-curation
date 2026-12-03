"""GaP connector for RoboTwin 2.0 (SAPIEN, aloha-agilex dual arm), built on RoboTwin's own robot API.

Every motion tool is the call RoboTwin privileged code makes (`envs/_base_task.py`): a pose target goes
through `Base_Task.move(Base_Task.move_to_pose(arm, pose))` -- RoboTwin's CuRobo planner, then
`take_dense_action` / `together_move_to_pose` at 250 Hz -- and a gripper target through
`Base_Task.move(Base_Task.open_gripper/close_gripper(arm, pos))`; two arms commanded together go through one
`move(left, right)` call, exactly as the privileged code move both arms at once. So a graph's episode runs the same
controller, the same physics and records the same frames as RoboTwin's own data generation.

Arms: arm_id 0 = left, 1 = right. Poses are world-frame Se3Pose dicts (wxyz) or [x, y, z, qw, qx, qy, qz].
The pose a motion tool takes and `robot.get_ee_pose` reports is RoboTwin's end pose (`Robot.get_*_ee_pose`,
the pose its planner targets); `robot.get_tcp_pose` is the gripper centre, 0.12 m along that frame's +x.

Observation: the four D435 cameras of the benchmark config (head_camera, front_camera, left_camera,
right_camera; 320x240): RGB, metric depth, OpenCV intrinsics and the camera-to-world pose (OpenCV axes).
No sim.* tool is registered under the vision profile: a graph sees cameras and its own joints only. Under the
privileged profile `build(..., privileged=True)` also registers the
read-only sim.* tools of `privileged.py`; the cameras are the same.
All tool calls are serialized (SAPIEN and CuRobo are not thread safe).
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np

from gap_core.errors import ToolError
from gap_core.types import make_pose

from .episode import ARMS, Episode

CAMERAS = ("head_camera", "front_camera", "left_camera", "right_camera")
FRAME_SIM_STEPS = 15        # task_config demo_clean save_freq
SIM_HZ = 250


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


def _pose(values) -> dict:
    v = [float(x) for x in values]
    return make_pose(v[:3], v[3:7])


def _constraint(value: Any, tool: str):
    if value is None:
        return None
    c = [float(x) for x in np.asarray(value, dtype=np.float64).reshape(-1)]
    if len(c) != 6:
        raise ToolError(tool, "constraint must be 6 weights [x, y, z, rx, ry, rz] (1 = hold that component)")
    return c


class RoboTwinConnector:
    def __init__(self, episode: Episode, cameras: tuple[str, ...] = CAMERAS, privileged: bool = False):
        self.episode = episode
        self.privileged = bool(privileged)
        self.camera_names = tuple(cameras)
        self._lock = threading.RLock()
        self._tool_registry = None

    # ------------------------------------------------------------------ plumbing
    @property
    def env(self):
        return self.episode.env

    @property
    def robot(self):
        return self.episode.env.robot

    @property
    def tool_registry(self):
        if self._tool_registry is None:
            from gap_core.tools import ToolRegistry
            reg = ToolRegistry()
            self._register(reg)
            self._tool_registry = reg
        return self._tool_registry

    def _locked(self, fn):
        import functools

        @functools.wraps(fn)
        def call(*a, **k):
            with self._lock:
                return fn(*a, **k)
        return call

    def _register(self, reg) -> None:
        def rc(name, fn, summary, tags=()):
            reg.register_callable(name, self._locked(fn), summary=summary, tags=tags)
        rc("robot.get_observation", self.get_observation,
           "All cameras (RGB, metric depth, intrinsics, camera-to-world pose) and both arms' joints and poses.")
        rc("robot.get_camera_pose", self.get_camera_pose, "One camera's camera-to-world pose (OpenCV axes).")
        rc("robot.get_ee_pose", self.get_ee_pose,
           "An arm's end pose (the frame motion tools take) in the world frame. arm_id 0 left, 1 right.")
        rc("robot.get_tcp_pose", self.get_tcp_pose,
           "An arm's gripper centre (0.12 m along the end pose's +x) in the world frame.")
        rc("robot.get_gripper", self.get_gripper, "An arm's gripper command: 1 open, 0 closed.")
        rc("robot.get_joint_state", self.get_joint_state, "An arm's 6 joint targets and measured angles, limits, gripper.")
        rc("robot.describe_arm", self.describe_arm, "Joints, limits, base pose, home end pose and frames of one arm.")
        rc("robot.describe_gripper", self.describe_gripper, "Gripper geometry and command range.")
        rc("robot.describe_workspace", self.describe_workspace, "Table height, arm bases, cameras, frame budget.")
        rc("robot.get_frame_count", self.get_frame_count,
           "Frames recorded so far in this episode and the episode's frame limit.")
        rc("robot.plan_to_pose", self.plan_to_pose,
           "Ask RoboTwin's CuRobo planner whether an arm can reach an end pose from where it is now; nothing moves.",
           tags=("planning",))
        rc("robot.go_to_pose", self.go_to_pose,
           "Move one arm to an end pose with RoboTwin's CuRobo planner (the other arm holds).", tags=("sim_step",))
        rc("robot.move_arms", self.move_arms,
           "Command both arms in one motion: each arm gets an end pose, a gripper fraction, or nothing "
           "(RoboTwin's move(left, right)).", tags=("sim_step",))
        rc("robot.move_to_joints", self.move_to_joints,
           "Move one arm to 6 joint angles along a time-optimal joint-space path (no collision check).",
           tags=("sim_step",))
        rc("robot.go_home", self.go_home, "Move one arm back to its start end pose (planned).", tags=("sim_step",))
        rc("robot.open_gripper", self.open_gripper, "Open one gripper (fraction 1 by default).", tags=("sim_step",))
        rc("robot.close_gripper", self.close_gripper, "Close one gripper (fraction 0 by default).", tags=("sim_step",))
        rc("robot.set_grip", self.set_grip, "Drive one gripper to a fraction (1 open .. 0 closed).", tags=("sim_step",))
        rc("robot.wait_steps", self.wait_steps, "Hold both arms and grippers for a number of frames.",
           tags=("sim_step",))
        if self.privileged:                    # graph profile 'privileged' only (never under vision)
            from .privileged import register as register_privileged
            register_privileged(self, rc)

    # ------------------------------------------------------------------ observation
    def _cameras(self) -> dict[str, dict]:
        e = self.env
        e._update_render()
        e.cameras.update_picture()
        rgb = e.cameras.get_rgb()
        depth = e.cameras.get_depth()
        config = e.cameras.get_config()
        out = {}
        for name in self.camera_names:
            if name not in rgb:
                continue
            ext = np.asarray(config[name]["extrinsic_cv"], dtype=np.float64)     # world -> camera, 3x4
            world_to_cam = np.eye(4)
            world_to_cam[:3, :4] = ext[:3, :4]
            cam_to_world = np.linalg.inv(world_to_cam)
            from scipy.spatial.transform import Rotation
            q = Rotation.from_matrix(cam_to_world[:3, :3]).as_quat()           # xyzw
            pose = np.concatenate([cam_to_world[:3, 3], [q[3], q[0], q[1], q[2]]])
            out[name] = {
                "name": name,
                "rgb": np.ascontiguousarray(rgb[name]["rgb"], dtype=np.uint8),
                "depth": (np.asarray(depth[name]["depth"], dtype=np.float64) / 1000.0).astype(np.float32),
                "intrinsics": np.asarray(config[name]["intrinsic_cv"], dtype=np.float64),
                "pose": _pose(pose),
                "pose_mat": cam_to_world,
            }
        return out

    def _arm_state(self, arm: str) -> dict:
        r = self.robot
        js = r.get_left_arm_jointState() if arm == "left" else r.get_right_arm_jointState()
        ee = r.get_left_ee_pose() if arm == "left" else r.get_right_ee_pose()
        return {"joint_state": {"positions": np.asarray(js[:-1], dtype=np.float64)},
                "gripper_fraction": float(js[-1]), "ee_pose": _pose(ee)}

    def get_observation(self) -> dict:
        cams = self._cameras()
        return {"cameras": [cams[n] for n in self.camera_names if n in cams],
                "arms": [self._arm_state(a) for a in ARMS]}

    def get_camera_pose(self, camera_name: str) -> dict:
        cams = self._cameras()
        if camera_name not in cams:
            raise ToolError("robot.get_camera_pose", f"unknown camera {camera_name!r}; cameras: {list(cams)}")
        return {"pose": cams[camera_name]["pose"], "pose_mat": cams[camera_name]["pose_mat"]}

    def get_ee_pose(self, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        return {"pose": _pose(self.robot.get_left_ee_pose() if arm == "left" else self.robot.get_right_ee_pose())}

    def get_tcp_pose(self, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        return {"pose": _pose(self.robot.get_left_tcp_pose() if arm == "left" else self.robot.get_right_tcp_pose())}

    def get_gripper(self, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        return {"position": float(self.robot.get_left_gripper_val() if arm == "left"
                                  else self.robot.get_right_gripper_val())}

    def _joints(self, arm: str):
        r = self.robot
        return r.left_arm_joints if arm == "left" else r.right_arm_joints

    def get_joint_state(self, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        r = self.robot
        js = r.get_left_arm_jointState() if arm == "left" else r.get_right_arm_jointState()
        joints = self._joints(arm)
        measured: list[float] = []
        try:
            ent = r.left_entity if arm == "left" else r.right_entity
            active = ent.get_active_joints()
            qpos = ent.get_qpos()
            measured = [float(qpos[active.index(j)]) for j in joints]
        except Exception:  # noqa: BLE001
            pass
        limits = [[float(v) for v in j.get_limits()[0]] for j in joints]
        return {"arm_id": ARMS.index(arm), "arm": arm, "names": [j.get_name() for j in joints],
                "positions": [float(v) for v in js[:-1]], "measured": measured, "limits": limits,
                "gripper": float(js[-1])}

    def describe_arm(self, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        r = self.robot
        ent = r.left_entity if arm == "left" else r.right_entity
        root = ent.get_root_pose()
        home = r.left_original_pose if arm == "left" else r.right_original_pose
        st = self.get_joint_state(arm_id)
        return {"arm_id": ARMS.index(arm), "arm": arm, "dof": 6, "joint_names": st["names"],
                "joint_limits": st["limits"], "base_pose": _pose(list(root.p) + list(root.q)),
                "home_ee_pose": _pose(home),
                "ee_pose": "RoboTwin end pose (Robot.get_*_ee_pose): the pose motion tools and plan_to_pose take; "
                           "+x of this frame points out through the fingers",
                "tcp": "gripper centre = ee pose translated 0.12 m along its +x (robot.get_tcp_pose)",
                "planner": "RoboTwin's CuRobo MotionGen (plan_single, 10 attempts) on the robot only; it does not "
                           "know the objects on the table"}

    def describe_gripper(self, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        r = self.robot
        scale = r.left_gripper_scale if arm == "left" else r.right_gripper_scale
        return {"type": "aloha-agilex parallel jaw (two prismatic fingers)", "fraction": "1 open .. 0 closed",
                "finger_joint_range_m": [float(v) for v in scale],
                "motion": "a gripper command ramps over 200 physics steps and holds 100 more (20 frames)",
                "open_test": "RoboTwin counts a gripper as open when its command is > 0.8"}

    def describe_workspace(self) -> dict:
        return {"frame": "world: z up, table top at z = 0.74 m (demo_clean: no table height randomization)",
                "arm_bases": {a: self.describe_arm(i)["base_pose"] for i, a in enumerate(ARMS)},
                "cameras": list(self.camera_names), "camera_size": [320, 240],
                "frame_period_s": FRAME_SIM_STEPS / SIM_HZ, "frame_limit": self.episode.horizon}

    def get_frame_count(self) -> dict:
        return {"frames": int(self.episode.frames), "frame_limit": int(self.episode.horizon)}

    # ------------------------------------------------------------------ motion helpers
    def _check_budget(self, tool: str) -> None:
        if self.episode.exhausted:
            raise ToolError(tool, f"episode frame limit reached ({self.episode.frames}/{self.episode.horizon} "
                                  "frames); nothing moves any more")

    def _result(self, before: int, **extra) -> dict:
        out = {"status": "ok", "frames": int(self.episode.frames - before), "frames_total": int(self.episode.frames)}
        out.update(extra)
        return out

    def _move(self, tool: str, left=None, right=None) -> dict:
        """One RoboTwin move() call with zero, one or two per-arm action lists (privileged code semantics)."""
        e = self.env
        self._check_budget(tool)
        before = self.episode.frames
        acts = [a for a in (left, right) if a is not None]
        if not acts:
            raise ToolError(tool, "nothing to do")
        e.plan_success = True
        ok = e.move(acts[0], acts[1] if len(acts) > 1 else None)
        if ok is False or e.plan_success is False:
            e.plan_success = True          # a failed plan moves nothing; the graph may try something else
            self.episode.plan_failures += 1
            raise ToolError(tool, "RoboTwin's planner found no path to the target (nothing moved)")
        return self._result(before, ee_pose={a: self.get_ee_pose(i)["pose"] for i, a in enumerate(ARMS)})

    def _arm_action(self, arm: str, pose=None, gripper=None, constraint=None, tool="robot.move_arms"):
        from envs.utils.action import Action, ArmTag
        if pose is not None and gripper is not None:
            raise ToolError(tool, f"{arm}: give a pose or a gripper fraction, not both")
        if pose is not None:
            kw = {"constraint_pose": _constraint(constraint, tool)} if constraint is not None else {}
            return ArmTag(arm), [Action(arm, "move", target_pose=_pose_list(pose, tool), **kw)]
        if gripper is not None:
            g = float(np.clip(float(gripper), 0.0, 1.0))
            return ArmTag(arm), [Action(arm, "open", target_gripper_pos=g)]   # "open"/"close" only name the default
        return None

    # ------------------------------------------------------------------ motion tools
    def plan_to_pose(self, pose: Any, arm_id: int = 0, constraint: Any = None) -> dict:
        arm = _arm(arm_id)
        target = _pose_list(pose, "robot.plan_to_pose")
        r = self.robot
        c = _constraint(constraint, "robot.plan_to_pose")
        res = (r.left_plan_path if arm == "left" else r.right_plan_path)(target, constraint_pose=c)
        ok = isinstance(res, dict) and res.get("status") == "Success"
        n = int(res["position"].shape[0]) if ok else 0
        return {"reachable": bool(ok), "physics_steps": n,
                "frames_estimate": (n // FRAME_SIM_STEPS + 2) if ok else None}

    def go_to_pose(self, pose: Any, arm_id: int = 0, constraint: Any = None) -> dict:
        arm = _arm(arm_id)
        act = self._arm_action(arm, pose=pose, constraint=constraint, tool="robot.go_to_pose")
        return self._move("robot.go_to_pose", act)

    def move_arms(self, left_pose: Any = None, right_pose: Any = None, left_gripper: float | None = None,
                  right_gripper: float | None = None, left_constraint: Any = None,
                  right_constraint: Any = None) -> dict:
        la = self._arm_action("left", left_pose, left_gripper, left_constraint)
        ra = self._arm_action("right", right_pose, right_gripper, right_constraint)
        return self._move("robot.move_arms", la, ra)

    def go_home(self, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        home = self.robot.left_original_pose if arm == "left" else self.robot.right_original_pose
        return self._move("robot.go_home", self._arm_action(arm, pose=list(home), tool="robot.go_home"))

    def set_grip(self, fraction: float, arm_id: int = 0) -> dict:
        arm = _arm(arm_id)
        out = self._move("robot.set_grip", self._arm_action(arm, gripper=fraction, tool="robot.set_grip"))
        out["position"] = self.get_gripper(arm_id)["position"]
        return out

    def open_gripper(self, arm_id: int = 0, fraction: float = 1.0) -> dict:
        return self.set_grip(fraction, arm_id)

    def close_gripper(self, arm_id: int = 0, fraction: float = 0.0) -> dict:
        return self.set_grip(fraction, arm_id)

    def move_to_joints(self, joint_config: Any, arm_id: int = 0) -> dict:
        tool = "robot.move_to_joints"
        arm = _arm(arm_id)
        if isinstance(joint_config, dict):
            joint_config = joint_config.get("positions")
        target = np.asarray(joint_config if joint_config is not None else [], dtype=np.float64).reshape(-1)
        if target.size != 6 or not np.all(np.isfinite(target)):
            raise ToolError(tool, "joint_config must be 6 finite joint angles (rad)")
        st = self.get_joint_state(arm_id)
        lim = np.asarray(st["limits"])
        if np.any(target < lim[:, 0] - 1e-6) or np.any(target > lim[:, 1] + 1e-6):
            raise ToolError(tool, f"target outside the joint limits {st['limits']}")
        self._check_budget(tool)
        r = self.robot
        planner = r.left_mplib_planner if arm == "left" else r.right_mplib_planner
        path = np.vstack([np.asarray(st["positions"]), target])
        try:
            _t, pos, vel, _acc, _dur = planner.TOPP(path, 1 / SIM_HZ, verbose=True)
        except Exception as exc:  # noqa: BLE001
            raise ToolError(tool, f"time parameterization failed: {exc}") from None
        if pos.shape[0] == 0:
            return self._result(self.episode.frames)
        before = self.episode.frames
        seq = {"left_arm": None, "left_gripper": None, "right_arm": None, "right_gripper": None}
        seq[f"{arm}_arm"] = {"position": pos, "velocity": vel}
        self.env.take_dense_action(seq)
        return self._result(before)

    def wait_steps(self, frames: int = 1) -> dict:
        tool = "robot.wait_steps"
        n = int(frames)
        if n < 1 or n > 200:
            raise ToolError(tool, "frames must be 1..200")
        self._check_budget(tool)
        r = self.robot
        before = self.episode.frames
        steps = n * FRAME_SIM_STEPS
        seq = {"left_gripper": None, "right_gripper": None}
        for arm in ARMS:
            js = r.get_left_arm_jointState() if arm == "left" else r.get_right_arm_jointState()
            seq[f"{arm}_arm"] = {"position": np.tile(np.asarray(js[:-1]), (steps, 1)),
                                 "velocity": np.zeros((steps, 6))}
        self.env.take_dense_action(seq)
        return self._result(before)


def build(episode: Episode, cameras: tuple[str, ...] = CAMERAS, privileged: bool = False) -> RoboTwinConnector:
    return RoboTwinConnector(episode, cameras=cameras, privileged=privileged)


__all__ = ["CAMERAS", "RoboTwinConnector", "build"]
