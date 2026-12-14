"""Shared Env for the RoboCasa adapters (benchmarks/robocasa, benchmarks/robocasa_kitchen), with the interface of
benchmarks/robosuite_common/rsenv.py.

Scene seeding: reset(seed) seeds numpy, python's random and the environment's own generator, from which RoboCasa draws
objects, placements and textures, and then rebuilds the scene. RoboCasa also orders its object lists by Python's string
hashes, so every process that builds scenes runs with PYTHONHASHSEED=0. Importing this module sets it for the worker
processes that collection, evaluation and rendering start."""
from __future__ import annotations

import json
import os
import random
import re
import sys

import numpy as np

os.environ["PYTHONHASHSEED"] = "0"


class Env:
    STILL_STEPS = 60    # control steps (3 s) of the start-scene check
    COUNTER_Z = None    # an object lying on the counter has its centre above this height (m)

    def __init__(self, task, raw, horizon, obs="lowdim", cameras=(), size=224):
        if sys.flags.hash_randomization:
            raise SystemExit("RoboCasa scenes need a fixed string hash: run this command with PYTHONHASHSEED=0")
        self.task, self.env, self.horizon, self.obs_mode = task, raw, int(horizon), obs
        self.cameras, self.size, self.t = list(cameras), int(size), 0

    def reset(self, seed=None):
        if seed is not None:
            np.random.seed(int(seed) % (2 ** 32))
            random.seed(int(seed))
            self.env.rng = np.random.default_rng(int(seed))
        self.env.unset_ep_meta()   # reset_to leaves the recorded episode's objects and layout
        self.t = 0
        self.env.reset()
        return self.observation()

    def observation(self):
        o = dict(self.env._get_observations(force_update=True))
        if self.obs_mode == "image":
            o.update(self.images())
        return o

    def images(self) -> dict:
        return {f"{c}_image": self.render(c, self.size, self.size) for c in self.cameras}

    def step(self, action):
        _, reward, _, info = self.env.step(np.asarray(action, dtype=np.float64))
        self.t += 1
        ok = self.success()
        info = dict(info or {}, reward=float(reward), success=ok, t=self.t)
        return self.observation(), bool(ok or self.t >= self.horizon), info

    def success(self) -> bool:
        return bool(self.env._check_success())

    def get_state(self):
        return np.array(self.env.sim.get_state().flatten())

    def set_state(self, s):
        self.env.sim.set_state_from_flattened(np.asarray(s))
        self.env.sim.forward()
        self.env.update_state()

    def reset_to(self, state: dict):
        """Load a recorded scene: {"states": flat state, "model": scene XML (optional), "ep_meta": RoboCasa's episode
        metadata as JSON (optional)}."""
        if "model" in state:
            self.env.set_ep_meta(json.loads(state.get("ep_meta") or "{}"))
            self.env.reset()
            self.env.reset_from_xml_string(self.env.edit_model_xml(state["model"]))
            self.env.sim.reset()
        self.set_state(state["states"])

    def restore(self, demo, state):
        """Load the scene of a recorded demonstration (its HDF5 attributes): the seeded reset where it gives the recorded
        scene, the recorded model otherwise."""
        self.reset(int(demo["seed"]))
        if scene_key(self.env.sim.model.get_xml()) == scene_key(demo["model_file"]):
            self.set_state(state)
        else:
            self.reset_to({"model": demo["model_file"], "ep_meta": demo["ep_meta"], "states": state})

    def scene_valid(self) -> bool:
        """False if the task's object leaves the counter while the robot stays still. The caller resets afterwards."""
        hold, body = self.still_action(), self.env.obj_body_id["obj"]
        for _ in range(self.STILL_STEPS):
            self.env.step(hold)
            if self.env.sim.data.body_xpos[body][2] < self.COUNTER_Z:
                return False
        return True

    def still_action(self):
        """The action that holds the robot's current pose."""
        raise NotImplementedError

    def episode_attrs(self) -> dict:
        """What a collection stores with each demonstration besides the scene model."""
        return {"ep_meta": json.dumps(self.env.get_ep_meta(), default=str)}

    def privileged(self) -> dict:
        """World pose of every object: {name: {"pos", "quat_wxyz", "body"}}"""
        d = self.env.sim.data
        return {name: {"pos": d.body_xpos[self.env.obj_body_id[name]].tolist(),
                       "quat_wxyz": d.body_xquat[self.env.obj_body_id[name]].tolist(), "body": o.root_body}
                for name, o in self.env.objects.items()}

    def render(self, camera, h=256, w=256):
        return np.ascontiguousarray(self.env.sim.render(camera_name=camera, height=h, width=w)[::-1])

    def close(self):
        self.env.close()

    @property
    def action_dim(self) -> int:
        return int(self.env.action_dim)


def scene_key(xml: str) -> str:
    """A scene's XML without the folders of its asset files, which differ between machines."""
    return re.sub(r'"[^"]*?/(robocasa|robosuite)/models/assets/', '"', xml)


def record_obs(obs: dict) -> dict:
    """What a collection records under obs/ at each step: every low-dimensional observation."""
    return {k: np.asarray(v, np.float32) for k, v in obs.items() if not k.endswith("_image") and np.ndim(v) >= 1}
