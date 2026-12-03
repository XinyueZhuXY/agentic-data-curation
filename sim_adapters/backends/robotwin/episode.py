"""One RoboTwin 2.0 episode, built exactly the way this repository's RoboTwin benchmark builds it.

Runs under the RoboTwin interpreter (SAPIEN + CuRobo, plus GaP). The task class, its args dict
(task_config/demo_clean.yml, aloha-agilex, cameras) and the seeded scene come from the benchmark's own
`rt_common.py` (`bench_root` = `benchmarks/robotwin` of this repository), and every episode is set up like
`benchmarks/robotwin/collect.py` sets up a demo:

    env = TaskCls(); env.setup_demo(now_ep_num=0, seed=SEED, **args, need_plan=True, save_data=False, render_freq=0)

A *frame* is one of RoboTwin's own recording points (`Base_Task._take_picture`: at the start and end of every
motion and every `save_freq` = 15 physics steps at 250 Hz inside it) -- exactly the frames a RoboTwin demo
stores and the unit the evaluation's step limit counts (`task_config/_eval_step_limit.yml`). The episode's
horizon is that step limit in frames.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np


class HorizonExhausted(RuntimeError):
    """Raised by a motion tool once the episode has used its frame budget."""


def import_bench(bench_root: str | os.PathLike):
    """benchmarks/robotwin/rt_common (chdirs into the RoboTwin checkout)."""
    root = str(Path(bench_root).expanduser().resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    import rt_common  # noqa: PLC0415
    rt_common.enter_robotwin()
    return rt_common


def step_limit(task: str) -> int:
    import yaml
    from envs import CONFIGS_PATH
    with open(os.path.join(CONFIGS_PATH, "_eval_step_limit.yml"), encoding="utf-8") as f:
        return int(yaml.safe_load(f)[task])


ARMS = ("left", "right")


class Episode:
    """Owns one RoboTwin task instance (reused across seeds, like collect.py's worker) and the frame counter."""

    def __init__(self, task: str, bench_root: str, task_config: str = "demo_clean", horizon: int | None = None,
                 code_dir: str | None = None, check_every_frame: bool = False):
        self.rt = import_bench(bench_root)
        self.task, self.task_config = task, task_config
        self.cls = self.rt.load_task_class(task, code_dir)
        self.args = self.rt.task_args(task, task_config)
        self.horizon = int(horizon or step_limit(task))
        self.env = self.cls()
        self.seed: int | None = None
        self.frames = 0
        self.frame_observers: list[Callable[[Any], None]] = []
        self.plan_failures = 0
        # RoboTwin's eval calls check_success() after every physics step and ends on the first success; tasks whose
        # check latches a stage flag while it holds (click_bell: stage_success_tag on the press) need it called
        # during the motion, as the privileged code's play_once and the eval do. True = call it at every recorded frame.
        self.check_every_frame = bool(check_every_frame)
        self._opened = False
        self._episodes = 0

    # --- lifecycle ------------------------------------------------------------------
    def reset(self, seed: int, before_frames: Callable[[Any], None] | None = None) -> Any:
        """Set up the seeded scene. `before_frames(env)` runs after setup_demo, before the frame counter is
        attached (benchmarks/robotwin/collect.py installs its recording hooks there)."""
        self.close()
        # the task instance is reused across seeds: drop the previous episode's instance-level wrappers
        for name in ("_take_picture",):
            self.env.__dict__.pop(name, None)
        self.seed = int(seed)
        self.env.setup_demo(now_ep_num=0, seed=self.seed,
                            **dict(self.args, need_plan=True, save_data=False, render_freq=0))
        self._opened = True
        self.frames, self.plan_failures = 0, 0
        self.frame_observers = []
        if before_frames is not None:
            before_frames(self.env)
        inner = self.env._take_picture          # RoboTwin's (a no-op when save_data is False) or a recorder's

        def take_picture(_inner=inner):
            _inner()
            self.frames += 1
            if self.check_every_frame:
                try:
                    self.env.check_success()
                except Exception:  # noqa: BLE001 - a check mid-motion must never break the episode
                    pass
            for observer in list(self.frame_observers):
                observer(self.env)
        self.env._take_picture = take_picture
        return self.env

    def close(self) -> None:
        if self._opened:
            self._episodes += 1
            try:
                self.env.close_env(clear_cache=(self._episodes % int(self.args.get("clear_cache_freq", 5)) == 0))
            finally:
                self._opened = False

    # --- scoring --------------------------------------------------------------------
    def success(self) -> bool:
        """The task's own check_success(), as RoboTwin's collect/code check reads it after play_once."""
        return bool(self.env.check_success())

    @property
    def exhausted(self) -> bool:
        return self.frames >= self.horizon

    # --- evaluator-only state ---------------------------------------------------------
    def privileged(self) -> dict[str, Any]:
        out = self.rt.object_poses(self.env)
        for arm in ARMS:
            out[f"{arm}_tcp"] = [float(v) for v in self.env.robot.get_left_tcp_pose()] if arm == "left" \
                else [float(v) for v in self.env.robot.get_right_tcp_pose()]
        return out

    def flat_state(self) -> np.ndarray:
        return self.rt.get_flat_state(self.env)
