"""Shared robosuite-family Env for the robomimic and MimicGen adapters.

The environment is built exactly as the dataset was recorded: robomimic's EnvRobosuite from the
dataset's `env_args` (stored in benchmarks/<bench>/tasks/<task>.env.json), so a policy trained on
the official data sees the same controller, control rate and observation keys.

Scene seeding: robosuite samples object placements and the robot's initial-joint noise from the
global numpy RNG (robosuite 1.4.1 and 1.5.1 alike), so `reset(seed)` seeds numpy (and python's
`random`) right before resetting. The same seed gives the same scene on the same simulator version.
"""

from __future__ import annotations

import importlib
import json
import os
import random
from pathlib import Path

import numpy as np


def _init_obs_utils(rgb_keys=()):
    import robomimic.utils.obs_utils as ObsUtils
    if ObsUtils.OBS_KEYS_TO_MODALITIES is None:
        ObsUtils.initialize_obs_utils_with_obs_specs(
            {"obs": {"low_dim": ["robot0_eef_pos"], "rgb": list(rgb_keys)}})


class Env:
    """Contract Env. Actions are the dataset's: OSC_POSE deltas per arm, 7-D per arm
    ([dx, dy, dz, dax, day, daz] scaled to +-1 -> +-5 cm / +-0.5 rad, gripper +1 close / -1 open),
    20 Hz control. Observations are robomimic obs dicts (low-dim keys as in the dataset; image keys
    `<camera>_image` as HxWx3 uint8 when obs="image")."""

    def __init__(self, task: str, env_meta: dict, horizon: int, obs: str = "lowdim",
                 cameras=None, size: int = 84, render: bool = False, needs_mimicgen: bool | str = False,
                 policy_obs: bool = False):
        if needs_mimicgen:   # the package that registers the environments: mimicgen, or the one named
            importlib.import_module("mimicgen" if needs_mimicgen is True else needs_mimicgen)
        import robomimic.utils.env_utils as EnvUtils
        self.task, self.horizon, self.obs_mode = task, int(horizon), obs
        self.match_dataset_render = needs_mimicgen is True  # see _match_dataset_render
        self.policy_obs = policy_obs  # True: robomimic-processed obs (images CHW float in [0,1]) for robomimic policies
        meta = json.loads(json.dumps(env_meta))
        image = obs == "image"
        self.cameras = list(cameras or (["agentview", "robot0_eye_in_hand"] if image else []))
        kw = meta["env_kwargs"]
        if image:
            kw.update(camera_names=self.cameras, camera_heights=size, camera_widths=size, camera_depths=False)
        _init_obs_utils([f"{c}_image" for c in self.cameras])
        self._rm = EnvUtils.create_env_from_metadata(
            env_meta=meta, render=False, render_offscreen=bool(image or render), use_image_obs=image)
        self.env = self._rm.env  # the raw robosuite env
        self.t = 0

    # ---- contract methods ----
    def reset(self, seed: int | None = None):
        if seed is not None:
            np.random.seed(seed % (2 ** 32))
            random.seed(seed)
        self.t = 0
        self._rm.reset()
        return self.observation()

    def _match_dataset_render(self):
        """Render like the official MimicGen datasets (pixel-identical, checked on kitchen_d1 / coffee_preparation_d1 /
        three_piece_assembly_d1 frames). With mujoco 2.3.2 bindings, assigning one element of vopt.geomgroup sets all
        six, so robosuite 1.4.1's `geomgroup[0]=0; geomgroup[1]=1` in _reset_internal leaves every group on (collision
        meshes drawn). The official frames correspond to `geomgroup[0] = 0` being the last assignment."""
        ctx = getattr(self.env.sim, "_render_context_offscreen", None)
        if ctx is not None and self.match_dataset_render and int(ctx.vopt.geomgroup[0]) != 0:
            ctx.vopt.geomgroup[0] = 0

    def observation(self):
        self._match_dataset_render()
        if self.match_dataset_render and self.obs_mode == "image":
            # Official frames (and every training image, via render_images.py) are rendered from stored states, i.e.
            # after mj_forward. Right after mj_step the kinematics still describe the pre-step pose, so recompute them
            # before observing. mj_forward only recomputes derived quantities; the simulator state is unchanged.
            self.env.sim.forward()
        o = self._rm.get_observation()
        if self.obs_mode == "image" and not self.policy_obs:  # robomimic returns CHW float in [0,1]; give HWC uint8
            for c in self.cameras:
                k = f"{c}_image"
                if k in o:
                    o[k] = (np.transpose(o[k], (1, 2, 0)) * 255.0).round().astype(np.uint8)
        return o

    def step(self, action):
        _, reward, _, info = self._rm.step(np.asarray(action, dtype=np.float64))
        self.t += 1
        ok = self.success()
        info = dict(info or {}, reward=float(reward), success=ok, t=self.t)
        return self.observation(), bool(ok or self.t >= self.horizon), info

    def success(self) -> bool:
        return bool(self._rm.is_success()["task"])

    def get_state(self):
        return np.array(self.env.sim.get_state().flatten())

    def set_state(self, s):
        self._rm.reset_to({"states": np.asarray(s)})

    def reset_to(self, state: dict):
        """Load {"states": flat state, "model": scene XML (optional)}."""
        self._rm.reset_to(state)

    def restore(self, demo, state):
        """Load the scene of a recorded demonstration (its HDF5 attributes) at a recorded state."""
        if demo.get("model_file") is not None:   # rebuild the episode's model first, as dataset_states_to_obs does
            self._rm.reset()
            self._rm.reset_to({"states": state, "model": demo["model_file"]})

    def privileged(self) -> dict:
        """World poses of every non-robot body: {name: {"pos": [3], "quat_wxyz": [4]}}."""
        sim = self.env.sim
        out = {}
        for i in range(sim.model.nbody):
            name = sim.model.body_id2name(i)
            if not name or name == "world" or name.startswith(("robot", "gripper", "mount", "base")):
                continue
            out[name] = {"pos": sim.data.body_xpos[i].tolist(), "quat_wxyz": sim.data.body_xquat[i].tolist()}
        return out

    def render(self, camera: str = "agentview", h: int = 256, w: int = 256):
        self._match_dataset_render()
        return self.env.sim.render(camera_name=camera, height=h, width=w)[::-1]

    @property
    def action_dim(self) -> int:
        return int(self.env.action_dim)

    def close(self) -> None:
        self.env.close()


def load_task_meta(bench_dir: str | Path, task: str) -> dict:
    p = Path(bench_dir) / "tasks" / f"{task}.env.json"
    if not p.exists():
        known = sorted(x.name[:-9] for x in (Path(bench_dir) / "tasks").glob("*.env.json"))
        raise SystemExit(f"unknown task {task}; known: {known}")
    return json.load(open(p))
