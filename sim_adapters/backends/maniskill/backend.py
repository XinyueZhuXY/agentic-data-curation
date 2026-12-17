"""ManiSkill3 (mani_skill 3.0.0b15, SAPIEN 3.0.0b1) tabletop tasks, Panda, camera-only GaP surface.

The sim_adapters backend of the ManiSkill benchmark (robosuite_shim/ beside it). Tasks: PegInsertionSide-v1 (panda_wristcam, base_camera + hand_camera, horizon 300) and
LiftPegUpright-v1 (robot panda, base_camera only, horizon 100). Per-task facts (robot, policy cameras, privileged
bodies, summaries, notes) live in TASKS below; the env's max_episode_steps = the task's development horizon.

Env = the policy's (ManiSkill's official Diffusion Policy RGB baseline, examples/baselines/diffusion_policy/train_rgbd.py):
``gym.make(env_id, obs_mode=..., control_mode="pd_ee_delta_pose", reward_mode="sparse", render_mode="rgb_array",
max_episode_steps=300, sim_backend="cpu", reconfiguration_freq=1, human_render_camera_configs=dict(shader_pack="default"))``.
The scene of a trial is ``env.reset(seed=trial_seed)`` (episode RNG + reconfiguration: peg/box sizes, poses, robot init
noise). Only the graph's cameras differ: the same sensors (base_camera, hand_camera) at a higher resolution with depth
(obs_mode "rgbd", sensor_configs width/height); they render and do not change the simulation
(checked: identical simulator states).

Action surface. The graph steps the 7-d normalized OSC action of the robosuite-family benchmarks ([dx,dy,dz,dax,day,daz,g],
robot-base frame; GaP's servo writes dpos/0.05 m and rotation error/0.5 rad). Each step becomes ManiSkill's normalized
pd_ee_delta_pose action, which is what the policy outputs and what demos record:
  pos   = 0.5 * a[0:3]                  (ManiSkill: +-1 = +-0.1 m target offset in the base frame)
  rot   = -5 * a[3:6], norm-clipped to 1 (ManiSkill b15 scales rotation by rot_lower = -0.1, Euler XYZ, base-aligned)
  grip  = -a[6]                         (ManiSkill: +1 open (0.04 m), -1 closed; GaP: +1 closes)
Frames. Connector world = the robot base (panda_link0 root at (-0.615, 0, 0), axis-aligned with the world). Public TCP =
the robosuite convention applied to ManiSkill's TCP link: tcp_pos + R_tcp @ [0, 0, -0.107], R_tcp @ Rz(pi/2).
Cameras: intrinsic_cv, cam-to-base pose in the OpenCV optical convention (x right, y down, z forward), metric depth
(ManiSkill int16 mm / 1000; invalid -> 0).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from sim_adapters import profiles
from sim_adapters.backends.base import InProcessBackend
from sim_adapters.episodes import audit_trace, json_safe
from sim_adapters.evidence import LOGS_FILE, STEPS_FILE, ScriptLogs, StepLog, episode_evidence, joint_margins
from sim_adapters.graph_report import graph_trace_summary, settle_trace
from sim_adapters.profiles import camera_size, uses_cameras

#: The policy's env kwargs (official DP RGB baseline, PegInsertionSide recipe of examples/baselines/diffusion_policy).
POLICY_KWARGS = dict(control_mode="pd_ee_delta_pose", reward_mode="sparse", render_mode="rgb_array",
                      max_episode_steps=300, sim_backend="cpu", reconfiguration_freq=1,
                      human_render_camera_configs=dict(shader_pack="default"))
POLICY_OBS_MODE = "rgb"


def _peg_insertion_summary(u: Any) -> dict[str, Any]:
    info = u.evaluate()
    return {"peg_head_pos_at_hole": np.round(_np(info["peg_head_pos_at_hole"])[0], 4).tolist(),
            "native_success": bool(_np(info["success"]).reshape(-1)[0])}


def _lift_peg_summary(u: Any) -> dict[str, Any]:
    p = _np(u.peg.pose.raw_pose)[0]
    R = Rotation.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()
    return {"peg_z": round(float(p[2]), 4), "peg_axis_z": round(float(abs(R[2, 0])), 4),   # |cos| of long axis vs vertical
            "native_success": bool(_np(u.evaluate()["success"]).reshape(-1)[0])}


#: Per-task facts. bodies(u) -> {name: raw_pose}; half(u, name) -> box half sizes (privileged debug views only).
TASKS: dict[str, dict[str, Any]] = {
    "PegInsertionSide-v1": dict(
        robot="panda_wristcam", cameras=("base_camera", "hand_camera"),
        home=(0.0, np.pi / 8, 0.0, -np.pi * 5 / 8, 0.0, np.pi * 3 / 4, -np.pi / 4),
        bodies=lambda u: {"peg": u.peg.pose.raw_pose, "box": u.box.pose.raw_pose,
                          "peg_head": u.peg_head_pose.raw_pose, "box_hole": u.box_hole_pose.raw_pose},
        objects=("peg", "box"), movable=("peg",),
        half=lambda u, name: (lambda L, r: np.array([L, r, r]) if name == "peg" else np.array([L, L, L]))(
            *_np(u.peg_half_sizes)[0][:2]),
        summary=_peg_insertion_summary,
        state=lambda u: {"peg_pose": _np(u.peg.pose.raw_pose)[0], "box_pose": _np(u.box.pose.raw_pose)[0],
                         "box_hole_pose": _np(u.box_hole_pose.raw_pose)[0], "peg_half_size": _np(u.peg_half_sizes)[0],
                         "box_hole_radius": float(_np(u.box_hole_radii).reshape(-1)[0])},
        success={"source": "mani_skill/envs/tasks/tabletop/peg_insertion_side.py: PegInsertionSideEnv.evaluate()",
                 "predicate": "success = has_peg_inserted()",
                 "terms": {"peg_head_pos_at_hole": "the centre of the peg's head end (the orange end) expressed in "
                                                   "the hole frame (x = hole axis)",
                           "x_flag": "peg_head_pos_at_hole.x >= -0.015 m",
                           "y_flag": "|peg_head_pos_at_hole.y| <= the hole radius (peg half width + 0.003 m)",
                           "z_flag": "|peg_head_pos_at_hole.z| <= the hole radius"},
                 "note": "success = x_flag and y_flag and z_flag, read once when the graph has finished."},
        state_keys={"peg_pose": "peg centre", "box_pose": "box with hole",
                    "box_hole_pose": "hole centre frame (x = hole axis)", "peg_half_size": "[L, r, r]",
                    "box_hole_radius": "r + 0.003 clearance", "task_flags": "native success and peg_head_pos_at_hole"},
    ),
    "LiftPegUpright-v1": dict(
        robot="panda", cameras=("base_camera",),
        home=(0.0, np.pi / 8, 0.0, -np.pi * 5 / 8, 0.0, np.pi * 3 / 4, np.pi / 4),
        bodies=lambda u: {"peg": u.peg.pose.raw_pose},
        objects=("peg",), movable=("peg",),
        half=lambda u, name: np.array([u.peg_half_length, u.peg_half_width, u.peg_half_width]),
        summary=_lift_peg_summary,
        success={"source": "mani_skill/envs/tasks/tabletop/lift_peg_upright.py: LiftPegUprightEnv.evaluate()",
                 "predicate": "success = is_peg_upright and close_to_table",
                 "terms": {"is_peg_upright": "| |euler_XYZ(peg quaternion).z| - pi/2 | < 0.08 rad, i.e. the peg's long "
                                             "(local x) axis is vertical; either end may be down",
                           "close_to_table": "| peg centre z - peg_half_length (0.12 m) | < 0.005 m, i.e. the peg "
                                             "stands on the table top (z = 0)"},
                 "note": "Read once, when the graph has finished."},
        state=lambda u: {"peg_pose": _np(u.peg.pose.raw_pose)[0],
                         "peg_half_size": np.array([u.peg_half_length, u.peg_half_width, u.peg_half_width])},
        state_keys={"peg_pose": "peg centre (long axis = local x)", "peg_half_size": "[0.12, 0.025, 0.025]",
                    "task_flags": "native success, peg_z (0.12 when standing), peg_axis_z (1 = long axis vertical)"},
    ),
}
TCP_OFFSET = np.array([0.0, 0.0, -0.107])


def _install_robosuite_shim() -> None:
    """GaP's OSC servo imports two numpy helpers from robosuite; the ManiSkill venv has no robosuite (see the shim)."""
    import importlib.util
    import sys

    if importlib.util.find_spec("robosuite") is None:
        shim = str(Path(__file__).resolve().parent / "robosuite_shim")
        if shim not in sys.path:
            sys.path.append(shim)


_install_robosuite_shim()
RZ90 = Rotation.from_euler("z", np.pi / 2).as_matrix()
CV_FROM_GL = np.diag([1.0, -1.0, -1.0])


def maniskill_action(action: Any) -> np.ndarray:
    """7-d robosuite-convention arm action -> ManiSkill normalized pd_ee_delta_pose action (float32)."""
    a = np.asarray(action, dtype=np.float64).reshape(7)
    out = np.empty(7, dtype=np.float64)
    out[0:3] = 0.5 * a[0:3]
    rot = -5.0 * a[3:6]
    norm = float(np.linalg.norm(rot))
    out[3:6] = rot / norm if norm > 1.0 else rot
    out[6] = -a[6]
    return out.astype(np.float32)


def _np(value: Any) -> np.ndarray:
    try:
        import torch
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(value)


def _unbatch(tree: Any) -> Any:
    if isinstance(tree, Mapping):
        return {k: _unbatch(v) for k, v in tree.items()}
    arr = _np(tree)
    return arr[0] if arr.ndim >= 1 and arr.shape[0] == 1 else arr


def _pose_matrix(raw_pose: Any) -> np.ndarray:
    """ManiSkill raw pose [x,y,z,qw,qx,qy,qz] -> 4x4."""
    p = np.asarray(raw_pose, dtype=np.float64).reshape(-1)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def render_backend(render_gpu: int | None) -> str:
    """Physical GPU id (site.toml) -> SAPIEN's CUDA ordinal under CUDA_VISIBLE_DEVICES ("gpu" = auto, as the policy)."""
    import os

    if render_gpu is None:
        return "gpu"
    visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    ordinal = visible.index(str(render_gpu)) if str(render_gpu) in visible else int(render_gpu)
    return f"cuda:{ordinal}"


def make_maniskill_env(env_id: str, *, obs_mode: str, width: int | None = None, height: int | None = None,
                       render_gpu: int | None = None, max_episode_steps: int | None = None) -> Any:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  (registers the tasks)

    kwargs = dict(POLICY_KWARGS, obs_mode=obs_mode)
    if max_episode_steps:
        kwargs["max_episode_steps"] = int(max_episode_steps)
    if width and height:
        kwargs["sensor_configs"] = dict(width=int(width), height=int(height))
    if render_gpu is not None:
        kwargs["render_backend"] = render_backend(render_gpu)   # renders only; never changes the simulation
    return gym.make(env_id, **kwargs)


class ManiSkillGapEnv:
    """GaP's pinned env surface (as gap.envs.robosuite_env.RobosuiteEnvAdapter) over one ManiSkill CPU env.

    Everything the connector or GaP's observation thread reads comes from the observation cached at the last
    reset/step, so no call renders or touches SAPIEN outside the main thread's step.
    """

    def __init__(self, env: Any, *, task_completed: Callable[[Any], bool], camera_names: list[str],
                 max_steps: int, video_stride: int = 1, seed: int = 0, gripper_metric_length: float = 0.04):
        self.env = env
        self.u = env.unwrapped
        self.camera_names = list(camera_names)
        self.max_steps = int(max_steps)
        self.video_stride = max(1, int(video_stride))
        self.gripper_metric_length = gripper_metric_length
        self._task_completed_fn = task_completed
        self._seed = int(seed)
        self._obs: dict[str, Any] = {}
        self._current_obs: dict[str, Any] = {}
        self._current_reward = 0.0
        self._current_done = False
        self._sim_step_count = 0
        self._gripper_fraction = 1.0
        self._record_frames = False
        self._video_frames: list[np.ndarray] = []
        self._step_observers: list[Callable[[np.ndarray, dict[str, Any], float, bool], None]] = []
        self.last_maniskill_action = np.zeros(7, dtype=np.float32)
        self._world_from_base = np.eye(4)

    # --- surface -------------------------------------------------------------------------

    @property
    def raw_env(self) -> Any:
        return self.u

    @property
    def raw_observation(self) -> dict[str, Any]:
        return self._current_obs

    def _cache(self, obs: Any) -> None:
        self._obs = _unbatch(obs)
        qpos = np.asarray(self._obs["agent"]["qpos"], dtype=np.float64)
        self._current_obs = {
            "robot0_joint_pos": qpos[:7].copy(),
            "robot0_gripper_qpos": qpos[7:9].copy(),
            "tcp_pose": np.asarray(self._obs["extra"]["tcp_pose"], dtype=np.float64),
        }

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        trial = self._seed if seed is None else int(seed)
        np.random.seed(trial)
        random.seed(trial)
        obs, _ = self.env.reset(seed=trial)
        self._world_from_base = _pose_matrix(_np(self.u.agent.robot.pose.raw_pose)[0])
        self._cache(obs)
        self._current_reward, self._current_done, self._sim_step_count = 0.0, False, 0
        self._gripper_fraction = float(np.clip(self._current_obs["robot0_gripper_qpos"][0] / self.gripper_metric_length,
                                               0.0, 1.0))
        self.last_maniskill_action = np.zeros(7, dtype=np.float32)
        if self._record_frames:
            self._video_frames.clear()
            self._capture_frame()
        return self.get_observation(), {}

    def _base_transform(self) -> tuple[np.ndarray, np.ndarray]:
        return self._world_from_base[:3, 3].copy(), self._world_from_base[:3, :3].T.copy()

    def to_base(self, T_world: np.ndarray) -> np.ndarray:
        return np.linalg.inv(self._world_from_base) @ T_world

    def _eef_pose(self) -> tuple[np.ndarray, np.ndarray]:
        T = self.to_base(_pose_matrix(self._current_obs["tcp_pose"]))
        R = T[:3, :3]
        pos = T[:3, 3] + R @ TCP_OFFSET
        xyzw = Rotation.from_matrix(R @ RZ90).as_quat()
        return pos, np.roll(xyzw, 1)

    def _camera_observation(self, camera: str) -> dict[str, Any]:
        data = self._obs["sensor_data"][camera]
        param = self._obs["sensor_param"][camera]
        rgb = np.ascontiguousarray(np.asarray(data["rgb"], dtype=np.uint8))
        depth = np.asarray(data["depth"], dtype=np.float32)[..., 0] / 1000.0
        depth[~np.isfinite(depth) | (depth <= 0)] = 0.0
        extrinsic = np.eye(4)
        extrinsic[:3, :4] = np.asarray(param["extrinsic_cv"], dtype=np.float64)
        cam_to_base = self.to_base(np.linalg.inv(extrinsic))
        xyzw = Rotation.from_matrix(cam_to_base[:3, :3]).as_quat()
        return {
            "images": {"rgb": rgb, "depth": depth},
            "intrinsics": np.asarray(param["intrinsic_cv"], dtype=np.float64),
            "pose": np.concatenate([cam_to_base[:3, 3], np.roll(xyzw, 1)]),
            "pose_mat": cam_to_base,
        }

    def get_observation(self) -> dict[str, Any]:
        pos, quat_wxyz = self._eef_pose()
        joints = self._current_obs["robot0_joint_pos"]
        obs: dict[str, Any] = {
            "robot_joint_pos_0": np.concatenate([joints, [self._gripper_fraction]]),
            "robot_cartesian_pos_0": np.concatenate([pos, quat_wxyz, [self._gripper_fraction]]),
        }
        for camera in self.camera_names:
            obs[camera] = self._camera_observation(camera)
        return obs

    def _advance(self, action: np.ndarray) -> None:
        if self._sim_step_count >= self.max_steps:
            raise RuntimeError(f"benchmark horizon exhausted after {self.max_steps} control steps")
        ms = maniskill_action(action)
        obs, reward, _terminated, _truncated, _info = self.env.step(ms)
        self.last_maniskill_action = ms
        self._cache(obs)
        self._current_reward = float(_np(reward).reshape(-1)[0])
        self._sim_step_count += 1
        self._gripper_fraction = float(np.clip(0.5 - 0.5 * float(action[-1]), 0.0, 1.0))
        self._current_done = self.task_completed()
        for observer in tuple(self._step_observers):
            observer(np.asarray(action, dtype=np.float64).copy(), self._current_obs, self._current_reward,
                     self._current_done)
        if self._record_frames and self._sim_step_count % self.video_stride == 0:
            self._capture_frame()

    def add_step_observer(self, observer: Callable[[np.ndarray, dict[str, Any], float, bool], None]) -> None:
        self._step_observers.append(observer)

    def apply_policy_action(self, action: np.ndarray) -> None:
        value = np.asarray(action, dtype=np.float64)
        if value.shape != (7,):
            raise ValueError(f"OSC_POSE action must have shape (7,), got {value.shape}")
        if not np.all(np.isfinite(value)) or np.any(np.abs(value) > 1.0):
            raise ValueError("OSC_POSE action must be finite and inside [-1, 1]")
        self._advance(value)

    def _set_gripper(self, fraction: float, arm_id: int = 0) -> None:
        if arm_id != 0:
            raise ValueError("one arm")
        self._gripper_fraction = float(np.clip(fraction, 0.0, 1.0))

    def _step_once(self) -> None:
        action = np.zeros(7, dtype=np.float64)
        action[-1] = 1.0 - 2.0 * self._gripper_fraction
        self._advance(action)

    def task_completed(self) -> bool:
        return bool(self._task_completed_fn(self.u))

    def compute_reward(self) -> float:
        return float(self._current_reward)

    def get_current_time_s(self) -> float:
        return self._sim_step_count / float(self.u.control_freq)

    def get_latency_info(self) -> dict[str, Any]:
        return {"control_steps": self._sim_step_count, "control_freq": float(self.u.control_freq)}

    def _render(self, camera: str) -> np.ndarray:
        return np.asarray(self._obs["sensor_data"][camera]["rgb"], dtype=np.uint8).copy()

    def _capture_frame(self) -> None:
        if self.camera_names:
            self._video_frames.append(self._render(self.camera_names[0]))

    def enable_video_capture(self, enabled: bool = True, *, clear: bool = True) -> None:
        self._record_frames = bool(enabled)
        if clear:
            self._video_frames.clear()
        if enabled and self._obs:
            self._capture_frame()

    def get_video_frames(self, *, clear: bool = False) -> list[np.ndarray]:
        result = list(self._video_frames)
        if clear:
            self._video_frames.clear()
        return result

    def close(self) -> None:
        pass   # the backend owns the ManiSkill env


class ManiSkillSceneAdapter:
    """GaP's scene adapter for this connector (debug checkpoints; under the privileged and hybrid profiles the spec
    tools come from sim_adapters/backends/maniskill/privileged.py).

    Bodies `peg`, `box` (+ frames `peg_head`, `box_hole`), all in the robot-base frame.
    """

    robot_link_prefixes = ("panda_",)

    def __init__(self, gap_env: ManiSkillGapEnv, spec: Mapping[str, Any] | None = None):
        self.env = gap_env
        self.spec = spec or TASKS["PegInsertionSide-v1"]

    def refresh(self) -> None:
        pass

    def reference_frame_name(self) -> str:
        return "robot_base"

    def _T(self, raw_pose: Any) -> np.ndarray:
        return self.env.to_base(_pose_matrix(_np(raw_pose)[0]))

    def _poses(self) -> dict[str, np.ndarray]:
        return {name: self._T(raw) for name, raw in self.spec["bodies"](self.env.u).items()}

    def _half(self, name: str) -> np.ndarray:
        return np.asarray(self.spec["half"](self.env.u, name), dtype=np.float64)

    def object_names(self) -> list[str]:
        return list(self.spec["objects"])

    task_object_names = object_names

    def movable_object_names(self) -> list[str]:
        return list(self.spec["movable"])

    def part_names(self, root: str) -> list[str]:
        return []

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray] | None:
        T = self._poses().get(name)
        if T is None:
            return None
        return T[:3, 3].copy(), np.roll(Rotation.from_matrix(T[:3, :3]).as_quat(), 1)

    def object_box(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        pose = self.object_pose(name)
        if pose is None or name not in self.spec["objects"]:
            return None
        return pose[0], self._half(name), pose[1]

    named_frame_pose = object_pose

    def feature_names(self, root: str) -> list[str]:
        return []

    def feature_box(self, root: str, feature: str):
        return None

    def articulation_names(self, root: str | None = None) -> list[str]:
        return []

    def articulation_state(self, name: str):
        return None

    def contact_pairs(self) -> list[tuple[str, str]]:
        return []

    def collision_feature_contact_pairs(self) -> list[tuple[str, str]]:
        return []

    def workspace_surface_box(self):
        # ManiSkill's TableSceneBuilder: table top at world z = 0; the robot base sits at its edge.
        T = self.env.to_base(np.eye(4))
        return T[:3, 3] + np.array([0.615, 0.0, -0.01]), np.array([0.7, 1.2, 0.01]), np.array([1.0, 0.0, 0.0, 0.0])

    def snapshot(self, env_id: int = 0) -> Any:
        from gap.runtime.verify.world import Body, Robot, World

        bodies = {}
        for name, T in self._poses().items():
            half = self._half(name) if name in self.spec["objects"] else np.full(3, 0.005)
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
            world = (T[:3, :3] @ corners.T).T + T[:3, 3]
            bodies[name] = Body(name=name, position=T[:3, 3].copy(),
                                quaternion_wxyz=np.roll(Rotation.from_matrix(T[:3, :3]).as_quat(), 1),
                                aabb_lower=world.min(axis=0), aabb_upper=world.max(axis=0),
                                linear_velocity=np.zeros(3), angular_velocity=np.zeros(3), contacts=frozenset())
        pos, quat = self.env._eef_pose()
        robot = Robot(body_name="panda_link0", joint_pos=self.env._current_obs["robot0_joint_pos"].copy(),
                      joint_names=tuple(f"panda_joint{i}" for i in range(1, 8)), ee_position=pos,
                      ee_quaternion_wxyz=quat, gripper_open_fraction=float(self.env._gripper_fraction))
        return World(env_id=int(env_id), bodies=bodies, robot_view=robot, time_s=self.env.get_current_time_s(),
                     robot_link_prefixes=self.robot_link_prefixes)

    __call__ = snapshot


LIFT_PEG_NOTES = (
    "ManiSkill3 LiftPegUpright-v1 (SAPIEN CPU simulation, 100 Hz physics, 20 Hz control; robot panda, no wrist camera). "
    "Each seed places one peg (a 0.24 m x 0.05 m x 0.05 m box, one half red, the other half blue) lying flat on the table "
    "with its long axis along the robot's forward axis, its centre at a random point of a 0.2 m x 0.2 m square in front "
    "of the robot (world x, y in [-0.1, 0.1]); the robot starts from its nominal pose with small joint noise. Success "
    "(ManiSkill's own evaluate()): the peg stands upright on one end on the table: its long axis vertical within about "
    "0.08 rad and its centre 0.12 m +- 5 mm above the table. Either end may be down. The check must hold when the graph "
    "ends, and the episode has only {horizon} control steps (5 s), so keep the motion short. "
    "Arm motion: each control step is converted to ManiSkill's pd_ee_delta_pose action (a target offset from the "
    "current end-effector pose; this surface commands up to 0.05 m and 0.1 rad per step, reached only partly within a "
    "step); the gripper target is continuous (fully open 0.04 m per finger: 0.08 m between the fingers for the 0.05 m "
    "wide peg). Camera: base_camera only, fixed at world (0.3, 0, 0.6) m (0.915 m in front of the "
    "robot base, 0.6 m up) looking back towards the robot at world (-0.1, 0, 0.1), 90 deg field of view, with metric "
    "depth. The robot base frame (world shifted by +0.615 m in x) is the connector world; the table top is at z = 0. "
    "The scene of a seed is reproducible bit for bit (same seed and actions give identical simulation states), so one "
    "run per candidate and seed is enough.")


class _BriefingView:
    """The state the briefing measures, in the robot base frame (the frame of every robot.* and sim.* tool):
    `bodies` (task objects as 4x4 poses), `joints` (arm and finger positions), `eef_pose` (public TCP),
    `task_flags`, plus the task's size entries."""

    def __init__(self, backend: "ManiSkillBackend", env: Any):
        self.backend = backend
        self.env = env

    def reset(self, env: Any, seed: int | None = None) -> Any:
        return self.backend.reset(env, seed)

    def state(self, env: Any, observation: Any, timestep: int) -> dict[str, Any]:
        u = getattr(env, "unwrapped", env)
        base_from_world = np.linalg.inv(_pose_matrix(_np(u.agent.robot.pose.raw_pose)[0]))
        bodies = {name: base_from_world @ _pose_matrix(_np(raw)[0])
                  for name, raw in self.backend.spec["bodies"](u).items()}
        T_tcp = base_from_world @ _pose_matrix(_np(u.agent.tcp.pose.raw_pose)[0])
        eef = np.eye(4)
        eef[:3, :3] = T_tcp[:3, :3] @ RZ90
        eef[:3, 3] = T_tcp[:3, 3] + T_tcp[:3, :3] @ TCP_OFFSET
        joints = list(u.agent.robot.get_active_joints())
        qpos = _np(u.agent.robot.get_qpos()).reshape(-1)
        sizes = {key: value for key, value in self.backend.spec["state"](u).items()
                 if "half_size" in key or "radius" in key}
        return {"bodies": bodies, "joints": {j.name: float(qpos[i]) for i, j in enumerate(joints)},
                "eef_pose": {"tcp": eef}, "task_flags": self.backend._summary(u), "sizes": sizes}


class ManiSkillBackend(InProcessBackend):
    """``environment``: env_name (registered ManiSkill task id), cameras (the policy's sensors)."""

    POLICY_CAMERAS = ("base_camera", "hand_camera")

    def __init__(self, task: Mapping[str, Any]):
        super().__init__(task)
        environment = task["environment"]
        self.env_id = str(environment["env_name"])
        if self.env_id not in TASKS:
            raise ValueError(f"no ManiSkill task spec for {self.env_id}; known: {sorted(TASKS)}")
        self.spec = TASKS[self.env_id]
        names = list(environment.get("cameras") or self.spec["cameras"])
        if tuple(names) != tuple(self.spec["cameras"]):
            raise ValueError(f"ManiSkill tasks render the policy's sensors {self.spec['cameras']}, got {names}")
        robot = environment.get("robot")
        if robot is not None and robot != self.spec["robot"]:
            raise ValueError(f"{self.env_id}: robot {robot} != the policy's {self.spec['robot']}")
        self.max_episode_steps = int(task["evaluation"]["splits"]["development"]["horizon"])

    def vision_sim_tools(self) -> frozenset[str]:
        listed = self.task["environment"].get("vision_sim_tools")
        return frozenset(str(n) for n in listed) if listed is not None else frozenset()

    def check_code_policy(self, path: Path) -> None:
        raise RuntimeError("the ManiSkill backend runs graphs only")

    # --- env -------------------------------------------------------------------------------

    def make_env(self, *, render: bool, camera: str, width: int, height: int, render_gpu: int) -> Any:
        del render, camera
        w, h = camera_size(self.task, width, height) if uses_cameras(self.task) else (None, None)
        return make_maniskill_env(self.env_id, obs_mode="rgbd", width=w, height=h, render_gpu=render_gpu,
                                  max_episode_steps=self.max_episode_steps)

    def reset(self, env: Any, seed: int | None = None) -> Mapping[str, Any]:
        obs, _ = env.reset(seed=int(seed or 0))
        return obs

    def success(self, env: Any) -> bool:
        u = getattr(env, "unwrapped", env)
        return bool(_np(u.evaluate()["success"]).reshape(-1)[0])

    def _summary(self, u: Any) -> dict[str, Any]:
        return self.spec["summary"](u)

    def state(self, env: Any, observation: Mapping[str, Any], timestep: int) -> Mapping[str, Any]:
        u = getattr(env, "unwrapped", env)
        return {"timestep": int(timestep), "qpos": _np(u.agent.robot.get_qpos())[0], **self.spec["state"](u),
                "task_flags": self._summary(u)}

    def state_schema(self, env: Any | None = None) -> Mapping[str, Any]:
        return {
            "read_only": True,
            "frame": "ManiSkill world (robot base at (-0.615, 0, 0), axis-aligned); raw poses [x,y,z,qw,qx,qy,qz]",
            "keys": {"qpos": "9 = 7 arm + 2 finger joints", **self.spec["state_keys"]},
            "benchmark": {"name": "ManiSkill3", "version": "mani_skill 3.0.0b15", "env_id": self.env_id,
                          "robot": self.spec["robot"], "policy": {"obs_mode": POLICY_OBS_MODE, **{
                              k: v for k, v in POLICY_KWARGS.items() if k != "human_render_camera_configs"},
                              "max_episode_steps": self.max_episode_steps}},
            "task_flags": {"native_success": "ManiSkill's evaluate()['success']"},
        }

    def action_spec(self) -> Mapping[str, Any]:
        return {"controller": "normalized OSC-style arm action, mapped to ManiSkill pd_ee_delta_pose",
                "shape": [7], "range": [-1.0, 1.0],
                "components": ["dx", "dy", "dz", "dax", "day", "daz", "gripper"], "strict_validation": True}

    def runtime_notes(self, mode: str) -> str:
        if self.env_id == "LiftPegUpright-v1":
            return LIFT_PEG_NOTES.format(horizon=self.max_episode_steps)
        return (
            "ManiSkill3 PegInsertionSide-v1 (SAPIEN CPU simulation, 100 Hz physics, 20 Hz control). Each seed draws a peg "
            "(half length 0.085-0.125 m, half width 0.015-0.025 m; orange head, white tail) lying flat on the table and a "
            "box of the same size with a square hole (peg half width + 3 mm clearance) whose position in the box face is "
            "random; both have random positions and yaw. Success (ManiSkill's own evaluate()): the centre of the peg's "
            "orange head end, expressed in the hole frame (x = hole axis), has x >= -0.015 m and |y|, |z| <= the hole "
            "radius, i.e. the head is inserted about half way through the box. The peg must be picked up, turned so its orange end faces the hole, and "
            "pushed in sideways (the hole axis is horizontal). The check must hold when the graph ends. "
            "Arm motion: each control step is converted to ManiSkill's pd_ee_delta_pose action (a target offset from the "
            "current end-effector pose; this surface commands up to 0.05 m and 0.1 rad per step, reached only partly within "
            "a step), so servo legs take more ticks than on the robosuite benchmarks; the gripper target is continuous (fully "
            "open 0.04 m per finger). Cameras: base_camera, fixed at world (0, -0.3, 0.2) m = 0.615 m in front of the "
            "robot base and 0.3 m to its right, looking along +y at (0, 0, 0.1) with a 90 deg field of view (the box "
            "stands at y 0.2-0.4 m in front of it, the peg at y -0.3-0 m, near or partly outside its lower edge), and "
            "hand_camera on the hand; both with metric depth. The robot base frame (world shifted by +0.615 m in x) is the "
            "connector world; the table top is at z = 0. The scene of a seed is reproducible bit for bit (measured: same "
            "seed and actions give identical simulation states across processes and camera settings), so one run per "
            "candidate and seed is enough.")

    def default_workers(self) -> int:
        return 8

    def render(self, env: Any, camera: str, width: int, height: int) -> Any:
        return None

    # --- the measured briefing ------------------------------------------------------------------

    def measure(self, env: Any, briefing_seeds: int, determinism_seeds: int) -> dict[str, Any]:
        """Measured on the installed simulator: the action-to-motion law, the tool surface, the arm, what the reset
        randomizes and whether episodes repeat. Rendered by `sim_adapters.briefing.render`."""
        from sim_adapters.backends.robosuite.common.statefacts import reset_distribution

        start = int(self.task["evaluation"]["splits"]["development"]["seed_start"])
        view = _BriefingView(self, env)
        briefing: dict[str, Any] = {"schema_version": "agent2policy-briefing/1", "task": self.task["id"],
                                    "environment": self.env_id}
        briefing["control"] = self._control_digest(env, start)
        briefing["success"] = dict(self.spec["success"])
        briefing["graph_runtime"] = self._runtime_digest(env, start)
        briefing["embodiment"] = self._embodiment_digest(env, start)
        reset = reset_distribution(view, env, range(start, start + max(1, int(briefing_seeds))), scopes=None)
        reset["frame"] = "robot base frame (the connector world: ManiSkill world shifted by +0.615 m in x)"
        reset["note"] = ("Positions are in the robot base frame, the frame every robot.* and sim.* tool uses. "
                         + reset["note"])
        briefing["reset_distribution"] = reset
        if determinism_seeds > 0:
            briefing["determinism"] = self._determinism(view, env, range(start, start + int(determinism_seeds)))
        return briefing

    def _gap_env(self, env: Any, seed: int) -> ManiSkillGapEnv:
        gap_env = ManiSkillGapEnv(env, task_completed=self.success, camera_names=[], max_steps=10 ** 6, seed=seed)
        gap_env.reset(seed)
        return gap_env

    def _control_digest(self, env: Any, seed: int, steps: int = 10) -> dict[str, Any]:
        """Full-scale commands from the start pose of `seed`: TCP travel per control step, and gripper closing."""
        import time

        def drive(axis: int, value: float) -> tuple[list[float], list[float], float]:
            gap_env = self._gap_env(env, seed)
            pos, quat = gap_env._eef_pose()
            R0 = Rotation.from_quat(np.roll(quat, -1))
            moves, turns = [], []
            t = time.time()
            for _ in range(steps):
                action = np.zeros(7)
                action[axis] = value
                action[6] = -1.0   # gripper open
                gap_env.apply_policy_action(action)
                new_pos, new_quat = gap_env._eef_pose()
                R1 = Rotation.from_quat(np.roll(new_quat, -1))
                moves.append(float(np.linalg.norm(new_pos - pos)))
                turns.append(float((R1 * R0.inv()).magnitude()))
                pos, R0 = new_pos, R1
            return moves, turns, (time.time() - t) / steps

        move_x, _, step_s = drive(0, 1.0)
        _, turn_z, _ = drive(5, 1.0)
        gap_env = self._gap_env(env, seed)
        finger = [float(gap_env._current_obs["robot0_gripper_qpos"][0])]
        for _ in range(steps):
            gap_env.apply_policy_action(np.array([0, 0, 0, 0, 0, 0, 1.0]))   # close (empty gripper)
            finger.append(float(gap_env._current_obs["robot0_gripper_qpos"][0]))
        settled = next((i for i in range(1, len(finger)) if abs(finger[i] - finger[-1]) < 1e-4), len(finger) - 1)
        u = getattr(env, "unwrapped", env)
        control_hz = float(u.control_freq)
        sim_hz = float(getattr(u, "sim_freq", 0.0) or 0.0)
        return {
            "controller": ("7-d normalized arm action [dx, dy, dz, dax, day, daz, gripper] in the robot base frame, "
                           "mapped to ManiSkill's normalized pd_ee_delta_pose action (pos = 0.5 * a[0:3], "
                           "rot = -5 * a[3:6] norm-clipped to 1, grip = -a[6])"),
            "control_delta": True,
            "control_freq_hz": control_hz,
            "sim_steps_per_action": int(round(sim_hz / control_hz)) if sim_hz else None,
            "law": (f"Measured from the start pose of seed {seed}, gripper open, no contact. {steps} full-scale "
                    f"translation commands (a[0] = 1, +x) moved the TCP "
                    + ", ".join(f"{v * 1000:.1f}" for v in move_x)
                    + f" mm in successive control steps ({sum(move_x) * 1000:.0f} mm in all). {steps} full-scale "
                    f"rotation commands (a[5] = 1) turned it "
                    + ", ".join(f"{np.degrees(v):.2f}" for v in turn_z)
                    + f" deg. One control step took {step_s:.3f} s of wall clock."),
            "gripper": (f"From fully open, a full close command (a[6] = 1, empty gripper) moved one finger from "
                        f"{finger[0]:.4f} m to {finger[-1]:.4f} m; it was within 0.1 mm of its final opening after "
                        f"{settled} control steps (per step: "
                        + ", ".join(f"{v:.4f}" for v in finger[:settled + 1]) + " m)."),
        }

    def _runtime_digest(self, env: Any, seed: int) -> dict[str, Any]:
        """The tools a graph of this profile can call, read off the connector the rollout builds."""
        gap_env = self._gap_env(env, seed)
        cameras = profiles.cameras(self.task, "base_camera")
        gap_env.camera_names = list(cameras)
        connector = self._connector(gap_env, cameras, seed, False)
        allowed = self.tool_allowed()
        if allowed is not None:
            profiles.filter_connector_tools(connector, allowed)
        connector.reset()
        if self.profile != "vision":
            from sim_adapters.backends.maniskill.privileged import install
            install(connector, gap_env, self.spec, self.success)
        registry = connector.tool_registry
        tools = {name: "available; " + (str(getattr(spec, "summary", "") or "").strip() or "registered")
                 for name, spec in sorted(registry._tools.items()) if allowed is None or allowed(name)}
        contract = [
            "The connector world is the robot base frame: ManiSkill world shifted by +0.615 m in x, axis-aligned; "
            "the table top is at z = 0.",
            "robot.get_ee_pose and the robot.* motion tools use the public TCP: ManiSkill's TCP link pose "
            "p + R @ [0, 0, -0.107], orientation R @ Rz(pi/2), expressed in the robot base frame.",
            "Camera poses are camera-to-base in OpenCV axes (x right, y down, z forward); depth is metric (0 = "
            "no return).",
        ]
        if self.profile == "vision":
            contract.append("Vision profile: no sim.* tool is registered and the preflight rejects a graph that "
                            "names one; object poses must come from the cameras.")
        else:
            contract.append(f"{self.profile.capitalize()} profile: the read-only sim.* tools "
                            "(sim_adapters/privileged_spec.py) over the task's objects; they never move anything.")
        return {"pose_contract": contract, "tools": tools,
                "checkpoints": ["Skill bundles register their own tools when the graph starts; the same profile "
                                "rule applies to them."]}

    def _embodiment_digest(self, env: Any, seed: int) -> dict[str, Any]:
        self.reset(env, seed)
        u = getattr(env, "unwrapped", env)
        joints = list(u.agent.robot.get_active_joints())
        qpos = _np(u.agent.robot.get_qpos()).reshape(-1)
        return {
            "note": (f"One Franka Panda (ManiSkill robot `{self.spec['robot']}`, 7 arm joints plus two finger "
                     "joints; fingers open to 0.04 m each). `starts at` is the reset pose of the first development "
                     "seed; each seed adds small joint noise around the task's nominal pose."),
            "robots": {self.spec["robot"]: {
                "model": "Panda", "base_body": "panda_link0",
                "joints": [{"name": j.name, "range_rad": [float(x) for x in _np(j.get_limits()).reshape(-1)[:2]]}
                           for j in joints],
                "rest_qpos": [float(x) for x in qpos[:len(joints)]],
            }},
        }

    def _determinism(self, view: "_BriefingView", env: Any, seeds: Any, steps: int = 40) -> dict[str, Any]:
        """The same seed and the same action sequence, twice; the largest difference in the final state."""
        from sim_adapters.backends.robosuite.common.statefacts import _probe_action, flatten_state

        seeds = list(seeds)
        runs = []
        for _ in range(2):
            digests = {}
            for seed in seeds:
                gap_env = self._gap_env(env, seed)
                for step in range(steps):
                    gap_env.apply_policy_action(_probe_action((7,), step))
                flat = flatten_state(view.state(env, None, steps), None)
                digests[seed] = np.concatenate([flat[key] for key in sorted(flat)])
            runs.append(digests)
        worst = max(float(np.max(np.abs(runs[0][s] - runs[1][s]))) for s in seeds)
        return {
            "seeds": seeds, "steps_per_seed": steps, "max_state_difference": worst,
            "deterministic": bool(worst == 0.0),
            "implication": (
                "Identical bytes on identical seeds give identical results, so a change in a measured score is "
                "caused by your edit, not by sampling noise: run each candidate once per seed, and screen on a "
                "small fixed seed set before spending a full split." if worst == 0.0 else
                "Repeated runs diverge, so a score difference may be noise. Compare candidates on the same seeds "
                "and treat small differences as unresolved."),
        }

    # --- episodes ----------------------------------------------------------------------------

    def run_one(self, env: Any, kind: str, artifact: Any, seed: int, config: Mapping[str, Any]) -> dict[str, Any]:
        if kind != "graph":
            raise RuntimeError("the ManiSkill backend runs graphs only")
        return self._graph_episode(env, Path(artifact), seed, config)

    def _connector(self, gap_env: ManiSkillGapEnv, cameras: list[str], seed: int, record_video: bool) -> Any:
        from gap.connector.robosuite import RobosuiteConnector
        from gap.envs.registry import EnvConfig, GripperSpec, WorkspaceSpec

        u = gap_env.u
        joints = [j for j in u.agent.robot.get_active_joints()][:7]
        limits = tuple(tuple(float(x) for x in _np(j.get_limits()).reshape(-1)[:2]) for j in joints)
        config = EnvConfig(
            arm_dof=7, num_arms=1, action_mode="osc_pose", control_freq=float(u.control_freq),
            home_joints=tuple(self.spec["home"]),   # the task's nominal start (+N(0, 0.02) per episode)
            joint_names=tuple(j.name for j in joints), joint_limits=limits, default_cameras=tuple(cameras),
            gripper=GripperSpec(name="PandaGripper", span_m=0.08, close_axis=(0.0, 1.0, 0.0),
                                approach_axis=(0.0, 0.0, 1.0), finger_reach_m=None, width_at_closed_m=0.0),
            workspace=WorkspaceSpec(surface_z=0.0, transport_z=None),
        )
        return RobosuiteConnector(gap_env, config, camera_names=cameras, record_video=record_video, seed=seed,
                                  scene_adapter=ManiSkillSceneAdapter(gap_env, self.spec),
                                  task_flags_provider=lambda: {"native_success": self.success(u)},
                                  condition_definitions={})

    def _graph_episode(self, env: Any, graph: Path, seed: int, config: Mapping[str, Any]) -> dict[str, Any]:
        import gap

        np.random.seed(seed)
        random.seed(seed)
        video_path = Path(config["video_dir"]) / f"seed_{seed}.mp4" if config["video_dir"] else None
        cameras = profiles.cameras(self.task, "base_camera")
        gap_env = ManiSkillGapEnv(env, task_completed=self.success, camera_names=cameras, max_steps=config["horizon"],
                                  video_stride=config["video_stride"], seed=seed)
        connector = self._connector(gap_env, cameras, seed, video_path is not None)
        allowed = self.tool_allowed()
        if allowed is not None:
            profiles.filter_connector_tools(connector, allowed)
        connector.reset()
        u = gap_env.u
        if self.profile != "vision":   # the shared privileged tools (sim_adapters/privileged_spec.py)
            from sim_adapters.backends.maniskill.privileged import install
            install(connector, gap_env, self.spec, self.success)
        log = StepLog()
        measure_error: list[str] = []
        joint_ranges = {j.name: [float(x) for x in _np(j.get_limits()).reshape(-1)[:2]]
                        for j in list(u.agent.robot.get_active_joints())[:7]}

        def margins() -> dict[str, float]:
            q = gap_env._current_obs["robot0_joint_pos"]
            if not joint_ranges:
                return {}
            return joint_margins({name: float(q[i]) for i, name in enumerate(joint_ranges)}, joint_ranges)

        def measure(action: Any, observation: Mapping[str, Any], reward: float, done: bool) -> None:
            try:
                log.add(gap_env._sim_step_count, np.asarray(action), margins(), self._summary(u))
            except Exception as error:   # diagnostics never void an episode
                if not measure_error:
                    measure_error.append(f"{type(error).__name__}: {error}")

        gap_env.add_step_observer(measure)
        measure(np.zeros(7), gap_env.raw_observation, 0.0, False)
        trace_dir = Path(config["trace_dir"]) / f"seed_{seed}"
        logs = ScriptLogs([graph, trace_dir]).install()
        try:
            result = gap.execute(graph, connector, trace_dir=trace_dir, checkpoints="warn",
                                 skills=profiles.skill_paths(self.task) or None)
        finally:
            logs.remove()
        steps = int(gap_env._sim_step_count)
        # the trace audit: a tool the profile refuses voids the episode
        violations = audit_trace(Path(result.trace_path), allowed) if result.trace_path else []
        success = self.success(u) and not violations
        if video_path is not None:
            connector.save_video(str(video_path), fps=max(1, 20 // config["video_stride"]))
        if violations:
            reason = f"surface_violation: {', '.join(violations)}"
        elif success:
            reason = "native_success"
        elif result.error is not None:
            reason = f"{type(result.error).__name__}: {result.error}"
        elif result.success:
            reason = "graph_success_without_native_success"
        else:
            reason = f"graph_{result.exit_status or 'failure'}"
        trace_path = str(result.trace_path) if result.trace_path else None
        if trace_path:
            log.dump(Path(trace_path) / STEPS_FILE)
            logs.dump(Path(trace_path) / LOGS_FILE)
        trace_summary = graph_trace_summary(trace_path)
        trace_path, failure_context = settle_trace(trace_path, success, config.get("trace_level", "summary"))
        evidence = episode_evidence(log.rows, int(config.get("trace_steps") or 0))
        row = {
            "seed": seed, "success": success, "steps": steps, "reward": float(gap_env.compute_reward()),
            "termination_reason": reason, "close_kind": result.exit_status,
            "events": (trace_summary or {}).get("logs", []),
            "measurement_error": measure_error[0] if measure_error else None,
            "initial": evidence["initial"], "final": evidence["final"],
            "joint_margin": evidence["joint_margin"], "pinned_joints": evidence["pinned_joints"],
            "trace": None if success else evidence["trace"],
            "video": str(video_path) if video_path is not None else None,
            "perception_perturbation": None,
            "graph": {"exit_status": result.exit_status, "execution_success": result.success,
                      "duration_seconds": result.duration_s, "trace_path": trace_path, "trace_summary": trace_summary,
                      "checkpoints": json_safe(result.checkpoint_results),
                      "error": str(result.error) if result.error else None},
        }
        if failure_context is not None:
            row["graph_failure_context"] = failure_context
        return row


__all__ = ["ManiSkillBackend", "ManiSkillGapEnv", "ManiSkillSceneAdapter", "maniskill_action", "make_maniskill_env"]
