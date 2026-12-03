"""One episode's perception errors: a preset's perturbations, drawn from the seed.

Backends use it in three places:

    model = PerceptionModel(preset, seed, Cameras(names, wrist={"wrist_cam": 0}))
    model.lag(camera)                      # how stale to serve this camera's images
    model.robot                            # {"tcp_offset" | "joint_offsets" | "base_pose": ...}
    frame = model.apply(camera, frame, step)   # after the backend's own kinematic correction
    model.lag_at(camera, step)             # lag plus sample-and-hold, when a camera is slower than control

A perturbation may return depth None (no_depth): the camera has no depth on the real cell.

`apply` takes the frame the camera *actually* saw (true depth, true pose) and returns what
the policy is told. Wrist-camera poses must already include the robot-side error (the
backend re-expresses them through the robot's reported kinematics, as on a real robot).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from sim_adapters.perturb.base import Cameras, Frame
from sim_adapters.perturb.registry import Preset, load_preset

TAG = 0x5E1F  # random-stream tag shared by every preset


class PerceptionModel:
    def __init__(self, preset: Preset | Any, seed: int, cameras: Cameras):
        self.preset = preset if isinstance(preset, Preset) else load_preset(preset)
        self.seed = int(seed)
        self.cameras = cameras
        self.perturbations = self.preset.build()
        # One stream per entry, so adding an entry never changes another's draw.
        self.draws = [p.draw(np.random.default_rng([self.seed, TAG, index]), cameras)
                      for index, p in enumerate(self.perturbations)]
        self.robot: dict[str, Any] = {}
        for perturbation, draw in zip(self.perturbations, self.draws):
            for key, value in perturbation.robot(draw).items():
                if isinstance(value, dict) and isinstance(self.robot.get(key), dict):
                    self.robot[key].update(value)
                else:
                    self.robot[key] = value

    @property
    def needs(self) -> set[str]:
        return {need for perturbation in self.perturbations for need in perturbation.needs}

    def lag(self, camera: str) -> int:
        return max([p.lag(camera, d) for p, d in zip(self.perturbations, self.draws)] or [0])

    def hold(self, camera: str, step: int) -> int:
        """Extra staleness at `step` from a camera slower than the control rate (frame_hold)."""
        return max([p.hold(camera, step, d) for p, d in zip(self.perturbations, self.draws)] or [0])

    def lag_at(self, camera: str, step: int) -> int:
        """How stale this camera's image is at `step`: transport lag plus sample-and-hold."""
        return self.lag(camera) + self.hold(camera, step)

    def apply(self, camera: str, frame: Frame, step: int) -> Frame:
        index = self.cameras.names.index(camera) if camera in self.cameras.names else len(self.cameras.names)
        T, K = np.asarray(frame.pose_mat, float), np.asarray(frame.intrinsics, float)
        rgb, true = frame.rgb, frame.depth
        depth = None if true is None else np.asarray(true, np.float32)
        # a held frame (frame_hold) is the same capture: its per-frame noise repeats until the next one
        capture = max(0, step - self.hold(camera, step))
        for order, (perturbation, draw) in enumerate(zip(self.perturbations, self.draws)):
            T = perturbation.camera_pose(camera, T, draw)
            K = perturbation.intrinsics(camera, K, draw)
            if depth is not None:
                rng = np.random.default_rng([self.seed, TAG, 1000 + order, capture, index])
                depth = perturbation.depth(camera, depth, np.asarray(true, np.float32), frame, draw, rng)
            if rgb is not None:
                rgb = perturbation.rgb(camera, rgb, draw)
                rng = np.random.default_rng([self.seed, TAG, 3000 + order, capture, index])
                rgb = perturbation.rgb_frame(camera, rgb, draw, rng)
        return replace(frame, rgb=rgb, depth=depth, intrinsics=K, pose_mat=T)

    def summary(self) -> dict[str, Any]:
        return {"preset": self.preset.name,
                "draws": [{"type": p.name, **({"draw": p.summary(d)} if d else {})}
                          for p, d in zip(self.perturbations, self.draws)]}
