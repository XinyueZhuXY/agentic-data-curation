"""LeRobot policies (DP, SmolVLA) behind benchmarks/robosuite_common/evaluate.py's policy interface.

    policy, env_kwargs = load(ckpt)          # registered in evaluate.py POLICY_LOADERS for "dp", "smolvla" (and "act")
    policy.start_episode()
    action = policy(ob=obs)                  # obs: rsenv.Env robomimic obs dict with <camera>_image HxWx3 uint8

The checkpoint (a train.py RUN dir, a checkpoints/<step> dir or a pretrained_model dir) says what it needs:
- cameras: the policy's image features observation.images.<name>; policies/to_lerobot.py names them after the
  robomimic obs key without `_image` (agentview_image -> agentview), so the env camera is <name>; the image size
  is the feature's height (e.g. 84 for MimicGen kitchen).
- state: the dataset's state keys, from RUN/policy.json -> dataset root -> dataset_meta.json `state_keys` (written by
  to_lerobot.py); default robomimic [robot0_eef_pos, robot0_eef_quat, robot0_gripper_qpos].
- task string (SmolVLA): the dataset's single task (meta/tasks.parquet).
Device: $POLICY_DEVICE (default "cpu": evaluate.py rolls out on CPU workers, one torch thread each).
Actions per chunk: $N_ACTION_STEPS (evaluate.py --n-action-steps; empty = the checkpoint's n_action_steps).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

DEFAULT_STATE = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]


class _Policy:
    def __init__(self, policy, cameras, state_keys, task):
        self.policy, self.cameras, self.state_keys, self.task = policy, cameras, state_keys, task

    def start_episode(self):
        self.policy.reset()

    def __call__(self, ob):
        images = {c: np.asarray(ob[f"{c}_image"]) for c in self.cameras}
        state = np.concatenate([np.asarray(ob[k], dtype=np.float32).reshape(-1) for k in self.state_keys])
        return self.policy.act(images, state, self.task)


def load(ckpt):
    from policies.lerobot.policy import LeRobotPolicy, find_policy_json, resolve_checkpoint

    device = os.environ.get("POLICY_DEVICE", "cpu")
    k = os.environ.get("N_ACTION_STEPS")  # set by evaluate.py --n-action-steps (ACT: actions executed per chunk)
    policy = LeRobotPolicy(ckpt, device=device, overrides={"n_action_steps": int(k)} if k else None)
    meta = find_policy_json(resolve_checkpoint(ckpt))
    root = (meta.get("dataset") or {}).get("root")
    state_keys, task = DEFAULT_STATE, ""
    if root and (Path(root) / "dataset_meta.json").is_file():
        fm = json.loads((Path(root) / "dataset_meta.json").read_text())
        state_keys = fm.get("state_keys") or state_keys
        task = (fm.get("tasks") or [""])[0]
    if root and not task:
        try:
            import pandas as pd
            task = str(pd.read_parquet(Path(root) / "meta" / "tasks.parquet").index[0])
        except Exception:  # noqa: BLE001
            task = ""
    cameras = policy.camera_keys
    if not cameras:
        raise ValueError(f"{ckpt}: no image features")
    size = None
    if root and (Path(root) / "meta" / "info.json").is_file():   # the training images' height (SmolVLA's config
        info = json.loads((Path(root) / "meta" / "info.json").read_text())   # holds the base model's 256)
        size = int(info["features"][f"observation.images.{cameras[0]}"]["shape"][0])
    if size is None:
        size = int(next(iter(policy.image_shapes.values()))[1]) if policy.image_shapes else 84
    env_kw = {"obs": "image", "cameras": cameras, "size": size}
    return _Policy(policy, cameras, state_keys, task), env_kw
