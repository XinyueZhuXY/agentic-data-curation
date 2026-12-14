"""robocasa_kitchen adapter: make_env(task, obs="lowdim"|"image", cameras=None, size=128) -> Env (RoboCasa v0.2 kitchens).

Robot: PandaOmron, a Panda arm with a parallel gripper on a mobile base with a torso lift, 20 Hz. Action (12):
  [0:6]   arm: operational-space delta (position 3, axis-angle 3) in the arm's base frame, 1 = 5 cm / 0.5 rad per step
  [6]     gripper: +1 close, -1 open
  [7:10]  base velocities: forward, left, counter-clockwise
  [10]    torso lift
  [11]    mode: +1 the base moves and carries the arm, -1 the arm moves
The environment is built as RoboCasa's `create_env` builds it, with the arguments of tasks/<task>.env.json (one fixed kitchen,
the target object's category). The Env also measures how far the mobile base drives (episode_info), which is no part of the
observations or the success check. Seeding, start-scene check and recorded scenes: benchmarks/robocasa_common/env.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.robocasa_common import env as common  # noqa: E402
from benchmarks.robocasa_common.env import record_obs  # noqa: E402,F401  (read by the collection)
from benchmarks.robosuite_common.rsenv import load_task_meta  # noqa: E402

BENCH = "robocasa_kitchen"
HORIZONS = {"pnp_counter_to_sink": 700}   # RoboCasa's horizon for the task
CAMERAS = {"pnp_counter_to_sink": ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]}
IMAGE_SIZE = 128                          # as in RoboCasa's datasets
# an episode counts as driven when the base gets this far from its start and covers this path (m)
DRIVE_DIST, DRIVE_PATH = 0.25, 0.50
BASE_STEP = 0.005                         # the path adds up moves of at least this length (m)
# a view from behind and above the robot for videos and stills (not a policy camera)
THIRD_PERSON = {"robot0_thirdview": dict(pos=[-1.3, 0.0, 1.4], quat=[0.6276, 0.32575, -0.32575, -0.6276],
                                         camera_attribs=dict(fovy="60"), parent_body="mobilebase0_support")}


class Env(common.Env):
    COUNTER_Z = 0.90

    def __init__(self, task, obs="lowdim", cameras=None, size=IMAGE_SIZE, render=False):
        import robocasa  # noqa: F401  registers the environments
        import robosuite
        from robocasa.utils.camera_utils import CAM_CONFIGS
        from robosuite.controllers import load_composite_controller_config
        CAM_CONFIGS.setdefault("PandaOmron", {}).update(THIRD_PERSON)
        meta = load_task_meta(HERE, task)
        raw = robosuite.make(meta["env_name"], **{
            **meta["env_kwargs"], "controller_configs": load_composite_controller_config(robot="PandaOmron"),
            "has_renderer": False, "has_offscreen_renderer": obs == "image" or render, "use_camera_obs": False,
            "use_object_obs": True, "ignore_done": True, "render_gpu_device_id": -1, "seed": 0})
        super().__init__(task, raw, HORIZONS[task], obs, cameras or CAMERAS[task], size)

    def base_xy(self):
        return self.env.sim.data.get_body_xpos("mobilebase0_base")[:2].copy()

    def reset(self, seed=None):
        obs = super().reset(seed)
        self.base_start = self.base_last = self.base_xy()
        self.base_dist = self.base_path = 0.0
        return obs

    def step(self, action):
        out = super().step(action)
        self.track()
        return out

    def track(self):
        """Adds the base's motion of one control step."""
        p = self.base_xy()
        moved = float(np.linalg.norm(p - self.base_last))
        if moved >= BASE_STEP:
            self.base_path, self.base_last = self.base_path + moved, p
        self.base_dist = max(self.base_dist, float(np.linalg.norm(p - self.base_start)))

    def episode_info(self) -> dict:
        """How far the base drove since the reset, stored with every episode."""
        return {"base_max_dist_m": round(self.base_dist, 3), "base_path_m": round(self.base_path, 3),
                "drove": bool(self.base_dist >= DRIVE_DIST and self.base_path >= DRIVE_PATH)}

    def images(self) -> dict:
        self.env.sim.forward()   # the cameras of the current state, as when rendering a recorded state
        return super().images()

    def still_action(self):
        a = np.zeros(self.action_dim)
        a[6] = a[11] = -1.0   # open gripper, arm mode
        return a

    def gap_connector(self, stepper=None, seed=None):
        from benchmarks.robocasa_kitchen.gap_connector import KitchenConnector
        return KitchenConnector(self, stepper, seed)


def episodes_summary(episodes: list) -> str:
    """The line on driving that a code check, collection or evaluation reports beside its success."""
    return f"succeeded and drove: {sum(e['success'] and e['drove'] for e in episodes)}/{len(episodes)}"


make_env = Env
