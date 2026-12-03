"""A perception preset (sim_adapters.perturb) wired into an RSS episode. Runs in the RSS interpreter.

Camera-side errors (reported camera poses and intrinsics,
depth and colour noise, holes, lag) act on the frames the policy is handed. Robot-side errors act on what
the robot believes about itself (``RssEpisode.set_belief``): encoder offsets and arm base errors move the
reported joints, the reported TCP, the wrist cameras' reported poses and the IK, while commands drive the
motors in the encoder frame. The simulator and the success check stay exact. A TCP offset is not
supported (``RssBackend.perception_support``).

Segment labels for a depth perturbation's surfaces: ``arm`` and ``hand`` (the robot's shapes; the hand is
everything from each wrist link out), every task object and fixture by name, and ``bench`` (the world's
own shapes). RSS's GL renderer reports shape index + 1 per pixel.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sim_adapters.perturb import Cameras, Frame, PerceptionModel
from sim_adapters.perturb.base import pose_vec


class RssPerception:
    """One episode's errors: build it before reset, `install` it on the episode after reset."""

    def __init__(self, preset: Any, seed: int, episode: Any):
        self.wrist = {spec.name: episode.arm_names.index(spec.parent_frame)
                      for spec in episode.camera_specs
                      if spec.name in episode.cameras and spec.parent_frame in episode.arm_names}
        self.model = PerceptionModel(preset, seed, Cameras(list(episode.cameras), dict(self.wrist)))
        if "segmentation" in self.model.needs:
            episode.render_segmentation = True
        self.segments = self._segments(episode)

    def summary(self) -> dict[str, Any]:
        return self.model.summary()

    @staticmethod
    def _segments(episode: Any) -> dict[str, np.ndarray]:
        env = episode.env
        labels = list(env.model.shape_label)
        body = env.model.shape_body.numpy()
        body_labels = list(env.model.body_label)
        ids = lambda keep: np.array(sorted(i + 1 for i, label in enumerate(labels) if keep(i, label)))  # noqa: E731
        task = env.task
        names = [e.name for e in task.entities]

        def robot(i: int, label: str) -> bool:
            return body[i] >= 0 and not any(label == n or label.startswith(n + "/") for n in names)

        def hand(i: int) -> bool:           # body labels are paths: a finger's runs through its wrist link
            return body[i] >= 0 and any(f"/{arm}_link_6" in body_labels[body[i]] for arm in episode.arm_names)

        out = {"arm": ids(lambda i, label: robot(i, label) and not hand(i)),
               "hand": ids(lambda i, label: robot(i, label) and hand(i)),
               "bench": ids(lambda i, label: body[i] < 0 and not any(label.startswith(n) for n in names))}
        for name in names:
            out[name] = ids(lambda i, label, n=name: label == n or label.startswith(n + "/"))
        return out

    def install(self, episode: Any) -> None:
        """After reset: fixed cameras' true poses (a rig-shared extrinsic error needs them), lags, the hook."""
        body_q = episode.bus.call(lambda: episode.env.state.body_q.numpy().copy())
        for spec in episode.camera_specs:
            if spec.name in episode.cameras and spec.name not in self.wrist:
                self.model.cameras.poses[spec.name] = np.asarray(spec.pose_on_body(body_q), float)
        episode.image_delay = {camera: self.model.lag(camera) for camera in self.model.cameras.names}
        episode.observation_hook = self.observe
        robot = self.model.robot
        offsets = {int(arm): np.asarray(v, float) for arm, v in (robot.get("joint_offsets") or {}).items()}
        base = {int(arm): np.asarray(E, float) for arm, E in (robot.get("base_pose") or {}).items()}
        if offsets or base:
            episode.set_belief(offsets, base)

    @property
    def moves_base(self) -> bool:
        return bool(self.model.robot.get("base_pose"))

    def observe(self, episode: Any, obs: dict) -> dict:
        for camera in self.model.cameras.names:
            block = obs.get(camera)
            if not isinstance(block, dict):
                continue
            segmentation = block.pop("segmentation", None)
            images = block["images"]
            frame = Frame(rgb=images.get("rgb"), depth=images.get("depth"), intrinsics=block["intrinsics"],
                          pose_mat=np.asarray(block["pose_mat"]), segmentation=segmentation, segment_ids=self.segments)
            frame = self.model.apply(camera, frame, episode._sim_step_count)
            images["rgb"], images["depth"] = frame.rgb, frame.depth
            block.update(intrinsics=frame.intrinsics, pose_mat=frame.pose_mat, pose=pose_vec(frame.pose_mat))
            if frame.depth is not None:
                block["depth_data"] = frame.depth
        return obs
