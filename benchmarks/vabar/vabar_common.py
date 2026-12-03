"""Shared layout for VABAR tool-hanging (YAM, bimanual) demos and the image policies that learn from them.

One definition of the policy interface, used by the offline demo renderer (render_offline.py) and by the policy
solution (policy.py), so recorded and evaluated observations go through the same code:

* control: the env runs at 60 Hz (tool_hanging_480hz@v1: control_hz 60, 8 substeps). The policy acts at
  60 / EVERY = 10 Hz.
* action (14): the env's ``joint_position`` layout, ``[left q0..q5, left grip, right q0..q5, right grip]``,
  read back with ``ActionJointPosition.target_action(env.control)`` (the applied targets, so it replays).
  The label for the frame at control step t is the target at step t + EVERY. At execution, joint targets are
  interpolated linearly from the current target to the predicted one over the EVERY steps; the gripper
  command switches at the first of them.
* state (14): ``[left/joint_q(6), left/gripper, right/joint_q(6), right/gripper]`` from ``obs["proprio"]``.
* images: cameras of the benchmark rig (POLICY_CAMERAS; default eye_in_hand_left, eye_in_hand_right), RGB only, from a
  dedicated renderer (:class:`PolicyRig`): RTX path tracer, the rig's cameras scaled to 320x180
  (``CameraSpec.scaled``, same intrinsics in normalized form), 2 tracer passes per frame. It is rebuilt at every
  reset and rendered exactly at control steps 0, EVERY, 2*EVERY, ... both when demos are recorded and when a
  policy is evaluated, so the two see the same render sequence. The graph's own perception renders through the
  env's renderer, never through this one. (Measured: 0.065 s a frame-set vs 0.32 s for the rig at 1280x720;
  mean |diff| 3.3/255 against the 1280x720 frames area-downscaled.)
"""

from __future__ import annotations

import numpy as np

EVERY = 6
import os as _os
# POLICY_CAMERAS: the policy's cameras (comma list; the rig also has overhead and side).
CAMERAS = tuple(_os.environ.get("POLICY_CAMERAS", "eye_in_hand_left,eye_in_hand_right").split(","))
WIDTH, HEIGHT = 320, 180
PASSES = 2
DOWNSCALE = 4
ARMS = ("left", "right")


class PolicyRig:
    """The policy's cameras: one RTX renderer over the env's scene, rebuilt per episode."""

    def __init__(self):
        self.renderer = None

    def reset(self, env) -> None:
        self.close()
        rig = [c for c in env._observable_rig("rtx") if c.name in CAMERAS]
        missing = set(CAMERAS) - {c.name for c in rig}
        if missing:
            raise RuntimeError(f"policy cameras missing from the rig: {sorted(missing)}")
        self.renderer = env.make_renderer("rtx", cameras=[c.scaled(WIDTH, HEIGHT) for c in rig], channels=("rgb",),
                                          accumulate=PASSES)

    def render(self, env) -> dict[str, np.ndarray]:
        frames = self.renderer.render(env.state)
        out = {}
        for cam in CAMERAS:
            f = frames[cam]
            rgb = _to_numpy(f["rgb"] if isinstance(f, dict) else f)[..., :3]
            out[cam] = np.ascontiguousarray(rgb, dtype=np.uint8)
        return out

    def close(self) -> None:
        if self.renderer is not None and hasattr(self.renderer, "close"):
            try:
                self.renderer.close()
            except Exception:
                pass
        self.renderer = None


def downscale(rgb: np.ndarray, factor: int = DOWNSCALE) -> np.ndarray:
    """Area downscale by an integer factor (cv2 INTER_AREA; equal to the block mean), for analysis only."""
    import cv2

    rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3])
    return cv2.resize(rgb, (rgb.shape[1] // factor, rgb.shape[0] // factor), interpolation=cv2.INTER_AREA)


def state_vector(proprio: dict) -> np.ndarray:
    parts = []
    for arm in ARMS:
        parts.append(np.asarray(proprio[f"{arm}/joint_q"], dtype=np.float32).reshape(-1))
        parts.append(np.asarray(proprio[f"{arm}/gripper"], dtype=np.float32).reshape(1))
    return np.concatenate(parts)


def target_action(env) -> np.ndarray:
    return np.asarray(env.controllers["joint_position"].target_action(env.control), dtype=np.float32)


def _to_numpy(x):
    if hasattr(x, "numpy") and not isinstance(x, np.ndarray):
        try:
            return x.numpy()
        except Exception:
            pass
    if hasattr(x, "cpu"):
        return x.cpu().numpy()
    return np.asarray(x)
