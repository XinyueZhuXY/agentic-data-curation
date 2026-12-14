"""robocasa adapter: make_env(task, obs="lowdim"|"image", cameras=None, size=224) -> Env (RoboCasa GR-1 tabletop tasks).

Robot: GR-1 humanoid (arms and waist) with two Fourier hands, whole-body inverse kinematics, 20 Hz. Action (24): the right
and left grip-site targets (position 3, axis-angle 3; absolute, in the robot's base frame), then the right and left hand
(6 each: pinky, ring, middle, index, thumb bend, thumb rotation). The environment is built from the released dataset's
env_args (tasks/<task>.env.json).

The policy's image is the head camera `egoview` with the crop of the released dataset. Seeding, start-scene check and
recorded scenes: benchmarks/robocasa_common/env.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.robocasa_common import env as common  # noqa: E402
from benchmarks.robocasa_common.env import record_obs  # noqa: E402,F401  (read by the collection)
from benchmarks.robosuite_common.rsenv import load_task_meta  # noqa: E402

BENCH = "robocasa"
HORIZONS = {"potato_microwave": 720}   # the benchmark's evaluation horizon
CAMERAS = {"potato_microwave": ["egoview"]}
EGO_SIZE = (640, 400)                  # rendered width, height: half of the dataset's 1280x800
EGO_CROP = (slice(155, 385), slice(55, 565))


class Env(common.Env):
    COUNTER_Z = 0.93

    def __init__(self, task, obs="lowdim", cameras=None, size=224, render=False):
        import robocasa  # noqa: F401  registers the environments
        import robosuite
        meta = load_task_meta(HERE, task)
        raw = robosuite.make(meta["env_name"], **{
            **meta["env_kwargs"], "has_renderer": False, "has_offscreen_renderer": obs == "image" or render,
            "use_camera_obs": False, "use_object_obs": True, "ignore_done": True, "render_gpu_device_id": -1})
        super().__init__(task, raw, HORIZONS[task], obs, cameras or CAMERAS[task], size)

    def render(self, camera="egoview", h=256, w=256):
        """The head camera square: the dataset's crop, resized to 720x480 and letterboxed. Any other view as it is."""
        if camera != "egoview" or h != w:
            return super().render(camera, h, w)
        import cv2
        img = super().render(camera, EGO_SIZE[1], EGO_SIZE[0])[EGO_CROP]
        img = cv2.resize(np.ascontiguousarray(img), (720, 480), interpolation=cv2.INTER_AREA)
        img = np.pad(img, ((120, 120), (0, 0), (0, 0)))
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    def still_action(self):
        from benchmarks.robocasa.skills import GR1Fourier
        robot = GR1Fourier(self)
        robot.start()
        return robot.command()

    def gap_connector(self, stepper=None, seed=None):
        from benchmarks.robocasa.gap_connector import RoboCasaConnector
        return RoboCasaConnector(self, stepper, seed)


make_env = Env
