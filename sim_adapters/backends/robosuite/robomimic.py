"""robomimic v1.5 tasks (robosuite 1.5.1): the environment exactly as the official datasets record it.

The task file carries the dataset's `env_args` (`environment.env_args`, copied verbatim from the
benchmark), and `make_env` builds the environment the way robomimic 0.3.1's `EnvRobosuite` does from
those arguments: the same kwargs overrides (no on-screen renderer, `ignore_done`, object observations,
no camera observations) and the same observables switched on (joint positions, eef velocities). The
connector's `reset(seed)` seeds numpy and `random` and resets, which is also how the benchmark seeds a
scene, so a seed names the same scene in both.

robosuite 1.5 controls the arm through a composite controller; the arm's own OSC controller is
`robot.part_controllers["right"]`. The digests below read that one.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any, Mapping

from sim_adapters.backends.robosuite.common import state as rs
from sim_adapters.backends.robosuite.mimicgen import MimicGenBackend
from sim_adapters.profiles import camera_size, cameras


def arm_controller(robot: Any) -> Any:
    parts = getattr(robot, "part_controllers", None)
    if parts:
        return parts.get("right") or next(iter(parts.values()))
    return getattr(robot, "controller", None)


class _ControllerView:
    """The arm controller with robosuite 1.4's `use_delta` name (1.5 says `input_type == "delta"`)."""

    def __init__(self, controller: Any):
        self._controller = controller
        self.use_delta = getattr(controller, "input_type", "delta") == "delta"

    def __getattr__(self, name: str) -> Any:
        return getattr(self._controller, name)


def controller_view(controller: Any) -> Any:
    # The digest reports type(controller).__name__, so the view carries the controller's class name.
    return type(type(controller).__name__, (_ControllerView,), {})(controller)


class RobomimicBackend(MimicGenBackend):
    """A robomimic v1.5 environment (Panda, OSC_POSE delta, 20 Hz). It shares the MimicGen backend's
    runtime notes, which describe the same Panda OSC connector."""

    def make_env(self, *, render: bool, camera: str, width: int, height: int, render_gpu: int,
                 env_name: str | None = None) -> Any:
        if self.profile == "vision":
            raise RuntimeError("robomimic tasks support the privileged and hybrid graph profiles only")
        try:
            import robosuite
        except ImportError as error:
            raise RuntimeError("robosuite is not importable; see README (simulators)") from error
        meta = copy.deepcopy(self.task["environment"]["env_args"])
        version = meta.get("env_version")
        if version and robosuite.__version__ != version:
            raise RuntimeError(f"task needs robosuite {version}, found {robosuite.__version__}")
        kwargs = dict(meta["env_kwargs"])
        # robomimic 0.3.1 EnvRobosuite(render=False, render_offscreen=render, use_image_obs=False)
        kwargs.update(has_renderer=False, has_offscreen_renderer=bool(render), ignore_done=True,
                      use_object_obs=True, use_camera_obs=False, camera_depths=False)
        if self.profile == "hybrid":   # the cameras render the scene and do not change the simulation
            camera_width, camera_height = camera_size(self.task, width, height)
            kwargs.update(has_offscreen_renderer=True, use_camera_obs=True, camera_depths=True,
                          camera_names=cameras(self.task, camera), camera_widths=camera_width,
                          camera_heights=camera_height)
        if render or self.profile == "hybrid":
            kwargs["render_gpu_device_id"] = int(render_gpu)
        env = robosuite.make(env_name or meta["env_name"], **kwargs)
        for name in env.observation_names:
            if "joint_pos" in name or "eef_vel" in name:
                env.modify_observable(observable_name=name, attribute="active", modifier=True)
        return env

    def control_digest(self, env: Any) -> Mapping[str, Any]:
        # The shared digest reads `env.robots[0].controller`; hand it the arm's part controller.
        view = SimpleNamespace(robots=[SimpleNamespace(controller=controller_view(arm_controller(env.robots[0])))],
                               control_freq=env.control_freq, model_timestep=env.model_timestep)
        return super().control_digest(view)
