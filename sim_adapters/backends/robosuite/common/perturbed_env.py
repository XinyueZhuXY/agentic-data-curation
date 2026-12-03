"""A robosuite camera view carrying a perception preset (sim_adapters.perturb).

The simulator, the controller and the native success check see the true state; only
`get_observation()` -- the policy's view -- is corrupted. This file only converts
between robosuite's observation and the shared `Frame`; the errors are the preset's.
"""

from __future__ import annotations

import collections
from typing import Any, Mapping

import numpy as np

from gap.envs.robosuite_env import RobosuiteEnvAdapter

from sim_adapters.backends.robosuite.common.vision_env import VisionRobosuiteEnvAdapter
from sim_adapters.perturb import Cameras, Frame, PerceptionModel
from sim_adapters.perturb.base import pose_vec

WRIST_CAMERA = "robot0_eye_in_hand"


def _pose_mat(pose: np.ndarray) -> np.ndarray:
    """[x, y, z, qw, qx, qy, qz] -> 4x4."""
    w, x, y, z = np.asarray(pose[3:7], float) / np.linalg.norm(pose[3:7])
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = pose[:3]
    return T


class PerturbedVisionEnv(VisionRobosuiteEnvAdapter):
    def __init__(self, env: Any, *, preset: Mapping[str, Any], seed: int, **kwargs: Any) -> None:
        super().__init__(env, **kwargs)
        wrist = {name: 0 for name in self.camera_names if name == WRIST_CAMERA}
        self.model = PerceptionModel(preset, seed, Cameras(list(self.camera_names), wrist))
        self._history: collections.deque = collections.deque(maxlen=16)
        self._cache_step = -1
        self._cache: dict[str, Any] = {}
        self.add_step_observer(self._record_frame)

    # --- frame history for lag ---------------------------------------------------

    def _images(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        keys = [f"{c}_{kind}" for c in self.camera_names for kind in ("image", "depth")]
        return {key: obs[key] for key in keys if key in obs}

    def _record_frame(self, action: Any, obs: Mapping[str, Any], reward: float, done: bool) -> None:
        self._history.append(self._images(obs))

    def reset(self, seed: int | None = None):
        self._history.clear()
        result = super().reset(seed)
        self._history.append(self._images(self._current_obs))
        self._cache_step = -1
        return result

    def start(self, observation: dict[str, Any]) -> None:
        super().start(observation)
        self._history.clear()
        self._history.append(self._images(self._current_obs))
        self._cache_step = -1

    def _camera_observation(self, camera: str, camera_index: int) -> dict[str, Any]:
        self._serving = camera
        return super()._camera_observation(camera, camera_index)

    def _image_source(self) -> Mapping[str, Any]:
        lag = self.model.lag(getattr(self, "_serving", ""))
        if lag and self._history:
            return self._history[max(0, len(self._history) - 1 - lag)]
        return self._current_obs

    # --- the policy's view -----------------------------------------------------------

    def _reported_tcp(self, T_true: np.ndarray) -> np.ndarray:
        E = self.model.robot.get("tcp_offset")
        return T_true if E is None else T_true @ E

    def get_observation(self) -> dict[str, Any]:
        fresh = self._cache_step != self._sim_step_count
        # Cameras are rendered and corrupted once per control step; later calls in the same
        # step (every robot.get_ee_pose) reuse that frame, as a real sensor frame would.
        observation = super().get_observation() if fresh else RobosuiteEnvAdapter.get_observation(self)
        pos, quat = self._eef_pose()
        T_true = _pose_mat(np.concatenate([pos, quat]))
        T_rep = self._reported_tcp(T_true)
        if "tcp_offset" in self.model.robot:
            cart = np.asarray(observation["robot_cartesian_pos_0"], dtype=np.float64).copy()
            cart[:7] = pose_vec(T_rep)
            observation["robot_cartesian_pos_0"] = cart
        if fresh:
            # Build the new frame aside and swap it in whole: GaP's ObservationStream reads
            # this cache from another thread, and must never see a half-filled camera set.
            cache = {}
            for camera in self.camera_names:
                block = observation.get(camera)
                if not isinstance(block, dict):
                    continue
                T = np.asarray(block["pose_mat"], float)
                if camera == WRIST_CAMERA:  # a wrist camera's pose is FK(reported TCP) x hand-eye
                    T = T_rep @ np.linalg.inv(T_true) @ T
                frame = self.model.apply(camera, Frame(rgb=block["images"]["rgb"], depth=block["images"]["depth"],
                                                       intrinsics=block["intrinsics"], pose_mat=T),
                                         self._sim_step_count)
                cache[camera] = {**block, "images": {"rgb": frame.rgb, "depth": frame.depth},
                                 "intrinsics": frame.intrinsics, "pose_mat": frame.pose_mat,
                                 "pose": pose_vec(frame.pose_mat)}
            self._cache = cache
            self._cache_step = self._sim_step_count
        for camera, block in self._cache.items():
            observation[camera] = {**block, "images": dict(block["images"])}
        return observation
