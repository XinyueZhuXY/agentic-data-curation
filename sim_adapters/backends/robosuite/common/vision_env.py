"""Calibrated RGB-D observation wrapper for host-owned robosuite environments."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation

from gap.envs.robosuite_env import RobosuiteEnvAdapter


class VisionRobosuiteEnvAdapter(RobosuiteEnvAdapter):
    """Expose camera RGB, metric depth, intrinsics and robot-base extrinsics."""

    def __init__(
        self,
        env: Any,
        *,
        task_completed: Callable[[Any], bool] | None = None,
        camera_names: list[str] | None = None,
        max_steps: int | None = None,
        video_stride: int = 1,
    ) -> None:
        super().__init__(
            env,
            task_completed=task_completed,
            camera_names=camera_names,
            max_steps=max_steps,
            video_stride=video_stride,
        )

    def start(self, observation: dict[str, Any]) -> None:
        """Adopt an observation from a reset the backend already did (code policies).

        The backend's own reset may differ from a plain `env.reset()` -- LIBERO restores
        an official initial state -- so a code episode resets through the backend and
        hands the result here instead of calling `reset`.
        """
        self._current_obs = dict(observation)
        self._current_reward = 0.0
        self._current_done = False
        self._sim_step_count = 0

    def _camera_size(self, camera_index: int) -> tuple[int, int]:
        def value(name: str, default: int) -> int:
            raw = getattr(self.env, name, default)
            array = np.asarray(raw).reshape(-1)
            return int(array[min(camera_index, len(array) - 1)]) if array.size else default

        return value("camera_widths", 512), value("camera_heights", 512)

    def _camera_observation(self, camera: str, camera_index: int) -> dict[str, Any]:
        width, height = self._camera_size(camera_index)
        model, data = self.env.sim.model, self.env.sim.data
        camera_id = int(model.camera_name2id(camera))
        fovy = float(model.cam_fovy[camera_id])
        focal = 0.5 * height / np.tan(np.deg2rad(fovy) / 2.0)
        intrinsics = np.array([
            [focal, 0.0, 0.5 * width],
            [0.0, focal, 0.5 * height],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        camera_world_rotation = np.asarray(data.get_camera_xmat(camera), dtype=np.float64)
        camera_world_position = np.asarray(data.get_camera_xpos(camera), dtype=np.float64)
        base_position, world_to_base = self._base_transform()
        optical_rotation = (
            Rotation.from_euler("y", np.pi).as_matrix()
            @ Rotation.from_euler("z", np.pi).as_matrix()
        )
        camera_base_rotation = world_to_base @ camera_world_rotation @ optical_rotation
        camera_base_position = world_to_base @ (camera_world_position - base_position)
        pose_matrix = np.eye(4, dtype=np.float64)
        pose_matrix[:3, :3] = camera_base_rotation
        pose_matrix[:3, 3] = camera_base_position
        quaternion_xyzw = Rotation.from_matrix(camera_base_rotation).as_quat()
        pose = np.concatenate([camera_base_position, np.roll(quaternion_xyzw, 1)])

        rgb_key, depth_key = f"{camera}_image", f"{camera}_depth"
        source = self._image_source()
        rgb = source.get(rgb_key)
        if rgb is None:
            rgb = self.env.sim.render(width=width, height=height, camera_name=camera)
        rgb = np.asarray(rgb, dtype=np.uint8)[::-1].copy()

        depth = source.get(depth_key)
        if depth is None:
            raise RuntimeError(
                f"vision graph requested camera {camera!r}, but {depth_key!r} is absent; "
                "construct the MimicGen environment with camera_depths=True"
            )
        from robosuite.utils.camera_utils import get_real_depth_map

        raw_depth = np.asarray(depth, dtype=np.float64)[::-1]
        raw_depth = np.clip(np.nan_to_num(raw_depth, nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        metric_depth = np.asarray(get_real_depth_map(self.env.sim, raw_depth), dtype=np.float32)
        if metric_depth.ndim == 3 and metric_depth.shape[-1] == 1:
            metric_depth = metric_depth[..., 0]
        return {
            "images": {"rgb": rgb, "depth": metric_depth},
            "intrinsics": intrinsics,
            "pose": pose,
            "pose_mat": pose_matrix,
        }

    def _render(self, camera: str) -> np.ndarray:
        """Video frames reuse the image robosuite already rendered this step.

        GAP's ObservationStream polls get_observation() from a background thread, and
        with video capture on the base class renders there while the main thread renders
        the step's camera observations: two threads in one EGL context segfault. Reading
        the step's image instead keeps every render on the main thread.
        """
        image = self._current_obs.get(f"{camera}_image")
        if image is None:
            return super()._render(camera)
        return np.asarray(image, dtype=np.uint8)[::-1].copy()

    def _image_source(self) -> Any:
        """Where camera images come from; a subclass may serve older frames (latency)."""
        return self._current_obs

    def get_observation(self) -> dict[str, Any]:
        observation = super().get_observation()
        for index, camera in enumerate(self.camera_names):
            observation[camera] = self._camera_observation(camera, index)
        return observation
