"""Contract Env over a RoboTwin 2.0 task (stable_2.0 branch, aloha-agilex, task_config demo_clean).

  from benchmarks.robotwin.env import make_env
  env = make_env("pick_dual_bottles", obs="image")
  obs = env.reset(2000000)
  obs, done, info = env.step(action)      # action: 14-d joint target, see below

Action space (what RoboTwin's ACT/DP output and what TASK_ENV.take_action(action, 'qpos') consumes):
  [left_arm q1..q6, left_gripper, right_arm q1..q6, right_gripper], absolute joint positions (rad),
  gripper in [0 closed, 1 open]. One step = one policy action; RoboTwin interpolates it with TOPP at
  1/250 s and runs the physics until the arm reaches it (roughly 15 physics steps per demo frame, since
  demos are saved every save_freq=15 sim steps at 250 Hz, i.e. ~16.7 Hz). The episode ends at the task's
  step limit (task_config/_eval_step_limit.yml) or on success.
Observations: obs="image": {"head_camera","left_camera","right_camera"}: HxWx3 uint8 (D435 320x240), plus
  "qpos" (14,), "endpose": left/right 7-d poses + grippers. obs="lowdim": qpos + endpose + privileged().
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rt_common  # noqa: E402


class Env:
    def __init__(self, task: str, obs: str = "image", cameras=None, task_config: str = "demo_clean",
                 code_dir: str | None = None):
        self.task, self.obs_mode, self.task_config = task, obs, task_config
        self.cameras = cameras or ["head_camera", "left_camera", "right_camera"]
        self.cls = rt_common.load_task_class(task, code_dir)
        self.args = rt_common.task_args(task, task_config, eval_mode=True, render_freq=0)
        self.inner = None
        self.seed = None

    # ---- episode ----
    def reset(self, seed: int):
        if self.inner is not None:
            self.inner.close_env()
        self.inner = self.cls()
        self.seed = int(seed)
        self.inner.setup_demo(now_ep_num=0, seed=self.seed, is_test=True, **self.args)
        return self._obs()

    def step(self, action):
        e = self.inner
        e.take_action(np.asarray(action, dtype=np.float64), action_type="qpos")
        done = bool(e.eval_success or e.take_action_cnt >= e.step_lim)
        return self._obs(), done, {"success": bool(e.eval_success), "steps": int(e.take_action_cnt)}

    def success(self) -> bool:
        return bool(self.inner.eval_success or self.inner.check_success())

    def close(self):
        if self.inner is not None:
            self.inner.close_env()
            self.inner = None

    # ---- state ----
    def get_state(self) -> np.ndarray:
        """Flat state (rt_common.state_layout): dynamic bodies' pose+velocity, articulations' root pose+qpos+qvel."""
        return rt_common.get_flat_state(self.inner)

    def set_state(self, s):
        rt_common.set_flat_state(self.inner, s)

    def privileged(self) -> dict:
        """Poses (x y z qw qx qy qz) of the task's objects plus both end-effector poses."""
        out = rt_common.object_poses(self.inner)
        out["left_endpose"] = list(self.inner.get_arm_pose("left"))
        out["right_endpose"] = list(self.inner.get_arm_pose("right"))
        return out

    def render(self, camera: str = "head_camera", h: int | None = None, w: int | None = None) -> np.ndarray:
        e = self.inner
        e._update_render()
        e.cameras.update_picture()
        img = e.cameras.get_rgb()[camera]["rgb"]
        if h and w and img.shape[:2] != (h, w):
            import cv2
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        return img

    def _obs(self):
        o = self.inner.get_obs()
        ja = o["joint_action"]
        qpos = np.asarray(ja["vector"], dtype=np.float32)
        out = {"qpos": qpos, "endpose": o.get("endpose", {})}
        if self.obs_mode == "image":
            for c in self.cameras:
                out[c] = o["observation"][c]["rgb"]
        else:
            out["privileged"] = self.privileged()
        out["raw"] = o
        return out


def make_env(task: str, obs: str = "image", cameras=None, **kw) -> Env:
    return Env(task, obs=obs, cameras=cameras, **kw)
