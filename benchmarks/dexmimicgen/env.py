"""dexmimicgen adapter: make_env(task, obs="lowdim"|"image", cameras=None) -> Env.

Simulator: robosuite 1.5.1 + DexMimicGen. The environment is built from the released dataset's env_args
(tasks/<task>.env.json). 20 Hz control; actions are 24 numbers.

drawer_cleanup  two Panda arms with Inspire dexterous hands (robot0 right, robot1 left). Per arm: OSC_POSE delta (6, in
                [-1, 1], 1 = 5 cm / 0.5 rad, robot base frame), hand joint targets (6).
pouring         GR-1 humanoid (fixed lower body) with Fourier hands, whole-body inverse kinematics: absolute world-frame
                targets of the grip sites, right then left (position 3, axis-angle 3), then the right and left hand (6 each).
Hand joint targets: [pinky, ring, middle, index, thumb bend, thumb rotation], radians.
Env methods are in benchmarks/robosuite_common/rsenv.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.robosuite_common import rsenv  # noqa: E402

BENCH = "dexmimicgen"
HORIZONS = {"drawer_cleanup": 550, "pouring": 400}   # official rollout horizons
CAMERAS = {"drawer_cleanup": ["agentview", "robot0_eye_in_hand", "robot1_eye_in_hand"],
           "pouring": ["agentview", "robot0_eye_in_right_hand", "robot0_eye_in_left_hand"]}


class Env(rsenv.Env):
    def gap_connector(self, stepper=None, seed=None):
        from benchmarks.dexmimicgen.gap_connector import DexMimicGenConnector
        return DexMimicGenConnector(self, stepper, seed)


def make_env(task: str, obs: str = "lowdim", cameras=None, size: int = 224, render: bool = False) -> Env:
    if obs == "image":
        cameras = cameras or CAMERAS[task]
    return Env(task, rsenv.load_task_meta(HERE, task), HORIZONS[task], obs=obs, cameras=cameras, size=size,
               render=render, needs_mimicgen="dexmimicgen")
