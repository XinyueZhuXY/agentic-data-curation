"""One RoboSimStudio episode behind the env surface every backend gives GaP. RoboSimStudio interpreter.

The simulator is RoboSimStudio's own: a task registered from a task root (``.task`` documents and the Python
beside them), built as ``robosimstudio_bench.Env`` on the CPU (MuJoCo's C library) with the GL renderer, and
driven through RSS's ``GapEnvFacade`` and ``make_connector``. This module adds only what sim_adapters needs
from every backend, so a graph, a code policy and the evaluator see the same contract on RSS as on the other
benchmarks:

* time moves only when the policy commands motion (or the runtime holds after a graph): an episode does
  not depend on how fast the machine thinks;
* an observation is ``robot_joint_pos_<i>`` (6 joints + gripper opening), ``robot_cartesian_pos_<i>``
  (TCP ``[x,y,z,qw,qx,qy,qz]`` + gripper opening) and, per camera, ``images.rgb``, ``images.depth`` (metres,
  0 = no return), ``intrinsics``, ``pose`` and ``pose_mat`` (T_world_cam, OpenCV axes); cameras render
  only when an observation is asked for;
* the horizon is a hard stop (:class:`HorizonExhausted`), step observers see every control step, and
  ``apply_policy_action`` takes the 14-D ``[q_L(6), g_L, q_R(6), g_R]`` absolute action;
* perception errors (``sim_adapters.perturb``) act on the reported frames through ``observation_hook``, and on what
  the robot believes about itself through :meth:`RssEpisode.set_belief` (encoder offsets, a base error):
  reported joints, TCP poses and wrist-camera poses, and the IK that solves for commands, all use the
  belief, while commands drive the motors in the encoder frame. The simulator and the success check stay
  exact.

Every touch of the simulator runs on one owner thread (:class:`Owner`), which pumps RSS's ``SimBus``.
"""
from __future__ import annotations

import collections
import copy
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

import newton
import warp as wp
from robosimstudio.core.bus import SimBus
from robosimstudio.core.math import quat_xyzw_to_wxyz
from robosimstudio_policy_agent.facade import GapEnvFacade

ARM_DOF = 6
BUS_TIMEOUT_S = 900.0          # an IK solve or a planner call runs on the owner thread and may take a while


class HorizonExhausted(RuntimeError):
    pass


class SteppedBus(SimBus):
    """RSS's bus, where waiting for a step takes one.

    RSS's tools were written against a rollout loop that steps the world on its own (``set_grip`` and
    ``wait_steps`` wait for steps to pass, the Cartesian servo waits for the next one). Here nothing steps
    by itself, so a wait advances the world: the arms hold their last commanded targets, one control step
    per step waited. Waiting costs simulated time and never depends on the wall clock.
    """

    def wait_for_step(self, *, after: int, timeout: float | None = None):
        facade = getattr(self, "facade", None)          # make_connector publishes it here
        if facade is None:
            return super().wait_for_step(after=after, timeout=timeout)
        while self.snapshot.step <= after:
            self.call(facade._step_holding)
        return self.snapshot


class Owner:
    """The thread that owns the simulator: it services the bus until closed."""

    def __init__(self, bus: SimBus):
        self.bus = bus
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="rss-sim", daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self.bus.pump():
                time.sleep(0.0002)

    def close(self) -> None:
        self._stop.set()
        self.thread.join(timeout=10)


def build_env(task_root: str, task_id: str, horizon: int) -> Any:
    """The task's ``Env`` on the CPU with the GL renderer. Owner thread."""
    import robosimstudio_bench as bench

    bench.add_task_root(task_root)
    env = bench.Env(task_id, device="cpu", renderer="gl", max_steps=int(horizon) + 1)
    env.obs_render_enabled = False         # cameras render when an observation asks
    return env


class BeliefView:
    """The env as the robot believes it: the real env in every respect but its ``state``, which is the belief.

    Handed to RSS's ``IKBackend``, so a solve is seeded from the reported joints and its solver is built
    on the believed arm bases.
    """

    def __init__(self, episode: "RssEpisode"):
        object.__setattr__(self, "_episode", episode)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._episode.env, name)

    @property
    def state(self) -> Any:
        return self._episode.reported_state()


class RssEpisode(GapEnvFacade):
    """RSS's GaP facade, extended to the sim_adapters env contract (see the module docstring)."""

    def __init__(self, env: Any, bus: SimBus, *, max_steps: int, cameras: tuple[str, ...], render: bool = True,
                 segmentation: bool = False):
        super().__init__(env, bus, max_steps=max_steps)
        self.cameras = tuple(c for c in cameras if any(spec.name == c for spec in env.cameras))
        self.render_enabled = bool(render)
        self.render_segmentation = bool(segmentation)
        self.observation_hook: Callable[["RssEpisode", dict], dict] | None = None
        self.image_delay: dict[str, int] = {}
        self._step_observers: list[Callable[["RssEpisode"], None]] = []
        self._history: collections.deque = collections.deque(maxlen=16)
        self._obs_cache: tuple[int, dict] | None = None
        # privileged code perceives the renderer's clean frame ("rgb_raw", where a task renderer supplies one);
        # the policy path (_observation called directly, or clean_rgb False) keeps the policy frame
        self.clean_rgb = False
        self._renderer = None
        self.camera_specs = tuple(env.cameras)       # this episode's: a task may move its fixed cameras per episode
        self.lighting: dict[str, Any] = {}
        self.lens: dict[str, dict[str, float]] = {}  # camera -> radial/tangential coefficients (episode's)
        self.gain: dict[str, np.ndarray] = {}         # camera -> RGB exposure gain (episode's)
        self._lens_maps: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self.last_obs: dict[str, Any] = {}
        self.last_info: dict[str, Any] = {}
        self.reset_info: dict[str, Any] = {}
        names = list(env.model.joint_label)
        starts = env.model.joint_q_start.numpy()
        lower, upper = env.model.joint_limit_lower.numpy(), env.model.joint_limit_upper.numpy()
        dof = env.model.joint_qd_start.numpy()
        self.joint_coords: dict[str, int] = {}
        self.joint_limits: dict[str, np.ndarray] = {}
        for arm in self.arm_names:
            for i in range(1, ARM_DOF + 1):
                name = f"{arm}_joint{i}"
                j = next(k for k, label in enumerate(names) if label == name or label.endswith("/" + name))
                self.joint_coords[name] = int(starts[j])
                self.joint_limits[name] = np.array([lower[dof[j]], upper[dof[j]]])
        self._first_joint = {arm_id: next(k for k, label in enumerate(names) if label.endswith(f"/{arm}_joint1"))
                             for arm_id, arm in enumerate(self.arm_names)}
        self.joint_offset: dict[int, np.ndarray] = {}
        self._belief_model = None
        self._belief_state = None
        self._env_step = env.step
        env.step = self._step_env           # every facade step goes through here (commands -> motor frame)

    # ----------------------------------------------------------------- episode
    def reset(self, episode_id: int | None = None) -> dict[str, Any]:
        info = super().reset(episode_id)
        self._episode_view()
        self._history.clear()
        self._obs_cache = None
        obs = self.bus.call(self.env.observe)
        self.bus.call(self.publish_step, 0.0, False, False, {"success": False}, obs=obs)
        self.reset_info = dict(info)
        self.reset_info["objects_start"] = {k: np.round(np.asarray(v, float), 4).tolist()
                                            for k, v in (obs.get("objects") or {}).items()}
        # what the task's sampler drew beyond the object poses (randomization, cameras, lights), for reports
        self.reset_info["draws"] = {k: v for k, v in self.env.episode.as_dict.items()
                                    if k not in ("object_xforms", "object_poses", "active")}
        return self.reset_info

    def _episode_view(self) -> None:
        """What this episode looks like through the cameras: a task's sampler may give ``camera_xforms``
        (camera name -> world pose ``(x, y, z, qx, qy, qz, qw)``, OpenCV axes), ``lighting`` (the GL
        renderer's ``light_direction`` and ``key_intensity``), ``camera_lens`` (camera name -> OpenCV
        distortion ``k1 k2 p1 p2 k3``, see :meth:`_distort`) and ``camera_gain`` (camera name -> RGB gain,
        a camera's own exposure and white balance); the colours the episode set in the model are drawn too. A renderer already built is restyled in place (rebuilding one costs seconds)."""
        from dataclasses import replace

        episode = self.env.episode
        moved = dict(episode.get("camera_xforms") or {})
        self.camera_specs = tuple(replace(spec, xform=tuple(float(v) for v in moved[spec.name]), parent_body=-1,
                                          parent_frame="") if spec.name in moved else spec
                                  for spec in self.env.cameras)
        self.lighting = dict(episode.get("lighting") or {})
        self.lens = {name: {k: float(v) for k, v in coeffs.items()}
                     for name, coeffs in dict(episode.get("camera_lens") or {}).items()}
        self.gain = {name: np.asarray(g, dtype=np.float32).reshape(-1)[:3]
                     for name, g in dict(episode.get("camera_gain") or {}).items()}
        if self._renderer is not None:
            self.bus.call(self._restyle, self._renderer, self.camera_specs)

    def _restyle(self, renderer: Any, specs) -> None:
        """A built GL renderer to this episode's cameras, lighting and model colours. Owner thread."""
        by_name = {spec.name: spec for spec in specs}
        renderer.cameras = type(renderer.cameras)(by_name.get(c.name, c) for c in renderer.cameras)
        m = renderer.mj_model
        colors = self.env.model.shape_color.numpy()
        for geom in range(m.ngeom):
            name = m.geom(geom).name
            if name.startswith("shape"):
                m.geom_rgba[geom, :3] = colors[int(name[len("shape"):])]
        if "light_direction" in self.lighting:
            m.light_dir[0] = np.asarray(self.lighting["light_direction"], dtype=np.float64)
        m.light_diffuse[0] = 0.6 * float(self.lighting.get("key_intensity", 1.0))   # gl.py's _KEY_DIFFUSE

    def add_step_observer(self, observer: Callable[["RssEpisode"], None]) -> None:
        self._step_observers.append(observer)

    # ----------------------------------------------------------------- belief
    def set_belief(self, offsets: dict[int, np.ndarray], base: dict[int, np.ndarray]) -> None:
        """What the robot believes about itself from now on: per-arm encoder offsets (reported = true +
        offset) and per-arm base errors (4x4, applied in the frame the arm's first joint is mounted in)."""
        self.joint_offset = {int(arm): np.asarray(v, dtype=np.float64) for arm, v in offsets.items()}
        model = self.env.model
        belief = model
        if base:
            belief = copy.copy(model)
            X = model.joint_X_p.numpy().copy()
            for arm, E in base.items():
                j = self._first_joint[int(arm)]
                T = np.eye(4)
                T[:3, :3] = _quat_xyzw_to_mat(X[j][3:7])
                T[:3, 3] = X[j][:3]
                moved = T @ np.asarray(E, dtype=np.float64)
                X[j][:3], X[j][3:7] = moved[:3, 3], _mat_to_quat_xyzw(moved[:3, :3])
            belief.joint_X_p = wp.array(X, dtype=wp.transform, device=model.device)
        self._belief_model = belief
        self._belief_state = model.state()
        self.bus.call(self._update_belief)

    def clear_belief(self) -> None:
        self.joint_offset, self._belief_model, self._belief_state = {}, None, None

    @property
    def belief_active(self) -> bool:
        return self._belief_model is not None

    def _update_belief(self) -> None:
        """FK of the believed model at the reported joints. Owner thread."""
        q = self.env.state.joint_q.numpy().copy()
        for arm_id, offset in self.joint_offset.items():
            arm = self.arm_names[arm_id]
            for i in range(ARM_DOF):
                q[self.joint_coords[f"{arm}_joint{i + 1}"]] += offset[i]
        self._belief_state.joint_q.assign(q)
        newton.eval_fk(self._belief_model, self._belief_state.joint_q, self.env.state.joint_qd, self._belief_state)

    def reported_state(self) -> Any:
        """The state the robot reports: the belief when one is set, the simulator's own otherwise."""
        return self._belief_state if self._belief_model is not None else self.env.state

    def _step_env(self, action=None, mode: str = "", **kwargs):
        """``env.step``, with joint commands taken from the encoder frame to the motors' (target - offset)."""
        if self.joint_offset and action is not None and mode == self.JOINT_MODE:
            action = np.array(action, dtype=np.float32, copy=True)
            per_arm = self.env.controllers[self.JOINT_MODE].per_arm
            for arm_id, offset in self.joint_offset.items():
                base = self._slot(self.arm_names[arm_id]) * per_arm
                action[base:base + ARM_DOF] -= offset.astype(np.float32)
        return self._env_step(action, mode=mode, **kwargs)

    # ----------------------------------------------------------------- stepping
    def _guard(self) -> None:
        if self.env.step_count >= self.max_steps:
            raise HorizonExhausted(f"benchmark horizon exhausted after {self.max_steps} control steps")

    def _step_holding(self) -> None:
        self._guard()
        super()._step_holding()

    def apply_joint_action(self, joints: np.ndarray, arm_id: int = 0) -> None:
        self._guard()
        super().apply_joint_action(joints, arm_id)

    def apply_policy_action(self, action: np.ndarray) -> None:
        """``[q_left(6), grip_left, q_right(6), grip_right]``, absolute; grip = open fraction (1 open)."""
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (2 * (ARM_DOF + 1),) or not np.all(np.isfinite(a)):
            raise ValueError(f"action must be 14 finite values [q_L(6), g_L, q_R(6), g_R], got shape {a.shape}")
        for arm_id in (0, 1):
            seg = a[arm_id * 7:(arm_id + 1) * 7]
            self._held[arm_id] = seg[:ARM_DOF].astype(np.float32)
            self._gripper_fraction[arm_id] = float(np.clip(seg[ARM_DOF], 0.0, 1.0))
            self.bus.call(self._write_gripper, arm_id)
        self.bus.call(self._step_holding)

    def publish_step(self, reward, terminated, truncated, info, *, obs=None) -> None:
        if self.belief_active:
            self._update_belief()
        super().publish_step(reward, terminated, truncated, info, obs=obs)
        if self.belief_active:
            # RSS's servo, TCP reads and camera poses read the snapshot's body poses: the robot's belief
            from dataclasses import replace
            self.bus.publish(replace(self.bus.snapshot, body_q=np.asarray(self._belief_state.body_q.numpy(),
                                                                             dtype=np.float64)))
        self.last_info = dict(info)
        self.last_obs = obs if obs is not None else {}
        self._history.append(self.env.state.body_q.numpy().copy())
        for observer in tuple(self._step_observers):
            observer(self)

    def hold_here(self) -> None:
        """Latch every arm's held target at its reported joints, the commanded pose "stay where you are" is.

        RSS's idle action is the *measured* configuration; with encoder offsets that is not a command in the
        encoder frame, and holding it would walk the arm by the offset every step.
        """
        proprio = self.get_proprioception()
        for arm_id in range(len(self.arm_names)):
            self._held[arm_id] = np.asarray(proprio[f"robot_joint_pos_{arm_id}"][:ARM_DOF], dtype=np.float32)

    def held_target(self, arm_id: int) -> np.ndarray:
        """The arm's held joint target: its last command, or the task's idle (home) target before one."""
        held = self._held.get(int(arm_id))
        if held is not None:
            return np.asarray(held, dtype=np.float64)
        idle = self.env.idle_action(self.JOINT_MODE)
        per_arm = self.env.controllers[self.JOINT_MODE].per_arm
        base = self._slot(self._arm(arm_id)) * per_arm
        return np.asarray(idle[base:base + ARM_DOF], dtype=np.float64)

    # ----------------------------------------------------------------- reading
    def measured_joints(self, arm_id: int) -> np.ndarray:
        return np.asarray(self.get_proprioception()[f"robot_joint_pos_{arm_id}"][:ARM_DOF])

    def gripper_opening(self, arm_id: int) -> float:
        return float(self.get_proprioception()[f"robot_joint_pos_{arm_id}"][ARM_DOF])

    def _proprioception(self, obs=None) -> dict[str, Any]:
        out = super()._proprioception(obs)
        for arm_id, arm in enumerate(self.arm_names):
            grip = float(out[f"robot_joint_pos_{arm_id}"][-1])
            if self.belief_active:
                offset = self.joint_offset.get(arm_id)
                if offset is not None:
                    out[f"robot_joint_pos_{arm_id}"][:ARM_DOF] += offset
                position, quat = self.env.arm(arm).ee_pose(self._belief_state)
                out[f"robot_cartesian_pos_{arm_id}"] = np.concatenate([position, quat_xyzw_to_wxyz(quat)])
            out[f"robot_cartesian_pos_{arm_id}"] = np.append(out[f"robot_cartesian_pos_{arm_id}"], grip)
        return out

    def get_observation(self) -> dict[str, Any]:
        step = self.env.step_count
        if self._obs_cache is not None and self._obs_cache[0] == step:
            return dict(self._obs_cache[1])
        obs = self.bus.call(self._observation, refresh_cameras=True, clean=self.clean_rgb)
        if self.observation_hook is not None:
            obs = self.observation_hook(self, obs)
        self._obs_cache = (step, obs)
        return dict(obs)

    def _observation(self, *, refresh_cameras: bool = False, obs=None, body_q=None, clean: bool = False) -> dict[str, Any]:
        if obs is None:
            obs = self.env.observe()
        out = self._proprioception(obs)
        out["instruction"] = obs.get("instruction", "")
        if refresh_cameras and self.render_enabled and self.cameras:
            out.update(self._camera_blocks(clean=clean))
        return out

    def renderer(self) -> Any:
        if self._renderer is None:
            channels = ("rgb", "depth", "seg") if self.render_segmentation else ("rgb", "depth")
            specs = [c for c in self.camera_specs if c.name in self.cameras]
            self._renderer = self.env.make_renderer("gl", cameras=specs, channels=channels, **self.lighting)
        return self._renderer

    def _camera_blocks(self, clean: bool = False) -> dict[str, Any]:
        """Every profile camera as RGB-D at this step (a lagged camera shows an older state, its pose current)."""
        body_q = self.reported_state().body_q.numpy()      # reported camera poses: a wrist camera rides the belief
        frames = self.renderer().render(self.env.state)
        for name, k in self.image_delay.items():
            if k > 0 and len(self._history) > k and name in frames:
                past = SimpleNamespace(body_q=SimpleNamespace(numpy=lambda q=self._history[-1 - k]: q))
                frames[name] = self.renderer().render(past)[name]          # the renderer reads only body_q
        out: dict[str, Any] = {}
        for spec in self.camera_specs:
            if spec.name not in self.cameras or spec.name not in frames:
                continue
            frame = frames[spec.name]
            if clean and "rgb_raw" in frame:
                frame = dict(frame, rgb=frame["rgb_raw"])
            if spec.name in self.lens:
                frame = self._distort(frame, spec, self.lens[spec.name])
            if spec.name in self.gain and "rgb" in frame:
                rgb = np.asarray(frame["rgb"], dtype=np.float32) * self.gain[spec.name]
                frame = dict(frame, rgb=np.clip(rgb, 0, 255).astype(np.uint8))
            T = np.asarray(spec.pose_on_body(body_q), dtype=np.float64)      # world <- camera, OpenCV axes
            from robosimstudio.core.math import xform_from_matrix
            xform = xform_from_matrix(T)
            depth = np.asarray(frame["depth"], dtype=np.float32)
            block = {"images": {"rgb": frame["rgb"], "depth": depth}, "depth_data": depth,
                     "intrinsics": np.asarray(spec.intrinsics, dtype=np.float64),
                     "pose": np.concatenate([xform[:3], quat_xyzw_to_wxyz(xform[3:7])]), "pose_mat": T}
            if "seg" in frame:
                block["segmentation"] = frame["seg"]
            if spec.name in self.lens:
                c = self.lens[spec.name]
                block["distortion"] = np.array([c.get(k, 0.0) for k in ("k1", "k2", "p1", "p2", "k3")])
            out[spec.name] = block
        return out

    def _distort(self, frame: dict[str, Any], spec: Any, coeffs: dict[str, float]) -> dict[str, Any]:
        """A pinhole frame as the camera's real lens forms it: each output pixel takes the pinhole pixel of
        its undistorted ray (OpenCV's model, same ``K``), so the picture -- and its depth and segmentation --
        bends as the recorded video does. A ray outside the pinhole view (a barrel lens's corners) is black."""
        import cv2

        K = np.asarray(spec.intrinsics, dtype=np.float64)
        key = (spec.name, int(spec.width), int(spec.height), tuple(K.ravel()), tuple(sorted(coeffs.items())))
        if key not in self._lens_maps:
            u, v = np.meshgrid(np.arange(spec.width, dtype=np.float64), np.arange(spec.height, dtype=np.float64))
            xd, yd = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
            k1, k2, k3 = (coeffs.get(k, 0.0) for k in ("k1", "k2", "k3"))
            p1, p2 = coeffs.get("p1", 0.0), coeffs.get("p2", 0.0)
            x, y = xd.copy(), yd.copy()
            for _ in range(40):                        # invert OpenCV's forward model by fixed point
                r2 = x * x + y * y
                radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
                dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
                x, y = (xd - dx) / radial, (yd - dy) / radial
            self._lens_maps[key] = ((K[0, 0] * x + K[0, 2]).astype(np.float32), (K[1, 1] * y + K[1, 2]).astype(np.float32))
        mx, my = self._lens_maps[key]
        out = dict(frame)
        for channel, interp in (("rgb", cv2.INTER_LINEAR), ("depth", cv2.INTER_NEAREST), ("seg", cv2.INTER_NEAREST)):
            if channel in frame:
                image = np.asarray(frame[channel])
                out[channel] = cv2.remap(image, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out

    # ----------------------------------------------------------------- scoring
    def task_completed(self) -> bool:
        return bool(self.last_info.get("success", False))

    def compute_reward(self) -> float:
        return float(self.last_info.get("reward", 0.0) or 0.0)

    def success_detail(self) -> dict[str, Any]:
        metrics = self.last_info.get("metrics") or {}
        return {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool)
                    else v) for k, v in metrics.items() if not k.startswith("goal.")}

    def get_latency_info(self) -> dict[str, Any]:
        return {"control_steps": int(self.env.step_count), "control_freq": float(self.env.pipeline.control_hz)}

    @property
    def _sim_step_count(self) -> int:              # the GaP connector reads this name
        return int(self.env.step_count)

    @_sim_step_count.setter
    def _sim_step_count(self, value: int) -> None:  # GapEnvFacade assigns it; the env's own count is the truth
        pass

    def close(self) -> None:
        def _close():
            if self._renderer is not None and hasattr(self._renderer, "close"):
                self._renderer.close()
            self._renderer = None
        try:
            self.bus.call(_close)
        except Exception:  # noqa: BLE001 - the bus may already be closed
            pass
        super().close()


def _quat_xyzw_to_mat(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat_to_quat_xyzw(R) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())     # wxyz
    return np.array([q[1], q[2], q[3], q[0]])
