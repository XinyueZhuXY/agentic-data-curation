"""Render only the camera frames an open-loop ACT policy can see during an evaluation episode.

An ACT policy with n actions per chunk (n > 0) queries the network only at control steps 0, n, 2n, ... (its action
queue is empty there); at every other step the images it is handed are ignored. With the policy sensor model on, the
images of a query at step q come from earlier source steps (per-camera lag and hold). This module computes, per
episode, which (step, camera) frames any query can show -- by running a probe copy of the episode's own
StudentSensors on step numbers -- and renders only those. Each rendered frame is the frame a full render would give:
the renderer and the image effects are keyed by the simulator's step count, not by a render counter. Proprioception
is read at every step.

LAZY_RENDER=0 renders every camera at every step. It is also off for episodes whose frames are saved (videos,
records), for temporal ensembling (n = 0) and when a perception hook or image delay is active. Demonstration
collection never uses this module (every step there is a training sample).
"""
from __future__ import annotations

import os

import numpy as np

from .common import CAMERAS, proprio


def enabled() -> bool:
    return os.environ.get("LAZY_RENDER", "1") == "1"


def usable(env, n: int) -> bool:
    return (enabled() and n > 0 and getattr(env, "observation_hook", None) is None
            and not any(k > 0 for k in getattr(env, "image_delay", {}).values()))


def source_table(make_sensors, seed: int, horizon: int):
    """[step] -> {camera: source step} for steps 0..horizon (identity without the sensor model)."""
    if make_sensors is None:
        return None
    probe = make_sensors(seed)                       # a separate instance: the episode's own one is untouched
    return [probe.images({c: g for c in CAMERAS}, g) for g in range(horizon + 1)]


def sources(table, q: int) -> dict:
    if table is None:
        return {c: q for c in CAMERAS}
    return table[q] if q < len(table) else {}


def needed_fixed(table, horizon: int, n: int) -> dict:
    """{step: set(cameras)} for queries at 0, n, 2n, ... (one act() per step, the queue refills when empty)."""
    need: dict[int, set] = {}
    for q in range(0, horizon + 1, n):
        for c, s in sources(table, q).items():
            need.setdefault(int(s), set()).add(c)
    return need


def observe(env, cameras) -> dict:
    """env.get_observation() rendering only `cameras` (an empty set renders nothing). Runs on the env's bus thread
    like get_observation; the renderer's camera list is restored afterwards."""
    cams = set(cameras)

    def _obs():
        obs = env._observation(refresh_cameras=False)
        if cams and env.render_enabled and env.cameras:
            r = env.renderer()
            full = r.cameras
            try:
                r.cameras = [s for s in full if s.name in cams]
                obs.update(env._camera_blocks())
            finally:
                r.cameras = full
        return obs

    return env.bus.call(_obs)


def policy_inputs(obs: dict, resize) -> tuple[dict, np.ndarray]:
    """common.policy_inputs, with None for cameras that were not rendered at this step."""
    images = {c: (resize(np.asarray(obs[c]["images"]["rgb"], dtype=np.uint8), c) if c in obs else None) for c in CAMERAS}
    return images, proprio(obs)
