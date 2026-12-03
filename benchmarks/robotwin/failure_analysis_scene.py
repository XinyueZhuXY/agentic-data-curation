"""Scene rebuilder for RoboTwin 2.0 tasks (SAPIEN 3), used by the failure analysis (agent/failure_analysis/scene_base.py is the MuJoCo counterpart).

  from failure_analysis_scene import Scene
  sc = Scene(run_dir)                 # run_dir/sources.json: {"demos": collect.py OUT.hdf5, "runs": {label: [eval *_steps/shard*.hdf5]}}
  sc.open("privileged_code", seed)            # rebuild that episode's scene (task, seed -> identical object layout)
  sc.set_state(states[t])             # write one recorded flat state (rt_common.state_layout) and update kinematics
  sc.contacts()                       # [(name_a, name_b)] of touching collision bodies
  sc.robot_parts()                    # {link name: "fingers" | "hand" | "arm (<link>)"} per arm (prefix left/right)
  sc.gripper_opening_mm("left")

Differences from the MuJoCo SceneBase (ids): SAPIEN has no global geom/body ids, so this scene speaks in entity /
link NAMES everywhere the MuJoCo one returns integer ids (contacts, robot_parts, finger sets). generation still
changes whenever a new scene is built. The robot is bimanual: every robot field exists per arm ("left", "right").

Rebuilding: open() calls the task's setup_demo(seed) with RoboTwin's demo_clean args (no planning, no rendering
loop), which reproduces the episode's initial scene exactly (seeded); recorded states then fully determine poses.
One task object per task class is kept and reused for every episode (as RoboTwin's eval does): a new one loads and
warms up two CuRobo planners (~16 s), a reused one rebuilds an episode's scene in ~1 s.
The task's code comes from the privileged code dir named in the demo file's env_args (or the official envs/<task>.py).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rt_common  # noqa: E402

ARMS = {"left": {"prefix": "fl_", "fingers": ("fl_link7", "fl_link8"), "hand": ("fl_link6", "left_camera"),
                 "arm_joints": [f"fl_joint{i}" for i in range(1, 7)], "finger_joints": ("fl_joint7", "fl_joint8")},
        "right": {"prefix": "fr_", "fingers": ("fr_link7", "fr_link8"), "hand": ("fr_link6", "right_camera"),
                  "arm_joints": [f"fr_joint{i}" for i in range(1, 7)], "finger_joints": ("fr_joint7", "fr_joint8")}}


class Scene:
    def __init__(self, run_dir, task: str | None = None, task_config: str = "demo_clean"):
        self.run_dir = Path(run_dir)
        src = self.run_dir / "sources.json"
        self.sources = json.loads(src.read_text()) if src.exists() else {}
        self.task, self.task_config = task, task_config
        self.code_dir = None
        if self.sources.get("demos"):
            import h5py
            with h5py.File(self.sources["demos"], "r") as f:
                ea = json.loads(f["data"].attrs["env_args"])
            self.task = self.task or ea["env_name"]
            self.code_dir = ea.get("env_kwargs", {}).get("teacher_dir")
        self.generation = 0
        self._key = None
        self.env = None
        self._cls, self._envs, self._args = {}, {}, None

    # ---- episodes
    def open(self, kind: str, seed: int) -> None:
        if self._key == (kind, int(seed)):
            return
        if self.env is not None:
            self.env.close_env()
        if kind not in self._cls:   # (loading the privileged code's <task>.py makes a new class object each time)
            self._cls[kind] = rt_common.load_task_class(self.task, self.code_dir if kind == "demo" else None)
        cls = self._cls[kind]
        if self._args is None:
            self._args = rt_common.task_args(self.task, self.task_config, need_plan=True, save_data=False, render_freq=0)
        # one task object per class, reused across episodes (setup_demo on a used object rebuilds the scene and resets
        # the robot, keeping its planners; see the module docstring)
        if cls not in self._envs:
            self._envs[cls] = cls()
        self.env = self._envs[cls]
        self.env.setup_demo(now_ep_num=0, seed=int(seed), **self._args)
        self._key = (kind, int(seed))
        self.generation += 1
        self._index_robot()

    def open_any(self) -> None:
        if self.env is None:
            import h5py
            with h5py.File(self.sources["demos"], "r") as f:
                g = f["data"]
                first = min(g, key=lambda k: int(k.rsplit("_", 1)[1]))
                seed = int(g[first].attrs["seed"])
            self.open("demo", seed)

    def set_state(self, state) -> None:
        rt_common.set_flat_state(self.env, state)
        for art in self.env.scene.get_all_articulations():
            art.set_pose(art.get_root_pose())          # refresh link poses from qpos (forward kinematics)
        self.env.scene.update_render()

    def state_layout(self):
        return rt_common.state_layout(self.env)

    # ---- robot
    def _index_robot(self):
        r = self.env.robot
        self.robot_entities = {"left": r.left_entity, "right": r.right_entity}
        self.links = {}
        for arm, ent in self.robot_entities.items():
            pre = ARMS[arm]["prefix"]
            arm_links = {f"{pre}base_link"} | {f"{pre}link{i}" for i in range(1, 9)} | set(ARMS[arm]["hand"])
            self.links[arm] = [l.get_name() for l in ent.get_links() if l.get_name() in arm_links]
        lo, hi = {}, {}
        for arm, ent in self.robot_entities.items():
            joints = {j.get_name(): j for j in ent.get_active_joints()}
            lim = np.array([joints[n].get_limit()[0] for n in ARMS[arm]["arm_joints"]])
            lo[arm], hi[arm] = lim[:, 0], lim[:, 1]
        self.joint_lower, self.joint_upper = lo, hi
        self.finger_links = {arm: set(ARMS[arm]["fingers"]) for arm in ARMS}

    def arm_qpos(self, arm: str) -> np.ndarray:
        ent = self.robot_entities[arm]
        names = [j.get_name() for j in ent.get_active_joints()]
        q = ent.get_qpos()
        return np.array([q[names.index(n)] for n in ARMS[arm]["arm_joints"]])

    def gripper_opening_mm(self, arm: str) -> float:
        ent = self.robot_entities[arm]
        names = [j.get_name() for j in ent.get_active_joints()]
        q = ent.get_qpos()
        # aloha fingers are two prismatic joints, each 0 (closed) .. 0.045 m (open), moving apart
        a, b = (q[names.index(n)] for n in ARMS[arm]["finger_joints"])
        return float((a + b) * 1000.0)

    def hand_pose(self, arm: str) -> list[float]:
        """end-effector pose (x y z qw qx qy qz) as RoboTwin's get_arm_pose reports it"""
        return list(self.env.get_arm_pose(arm))

    def robot_parts(self) -> dict[str, str]:
        out = {}
        for arm in ARMS:
            for name in self.links[arm]:
                out[name] = ("fingers" if name in ARMS[arm]["fingers"] else
                             "hand" if name in ARMS[arm]["hand"] else f"arm ({name.split('_')[-1]})")
        return out

    def object_poses(self) -> dict:
        return rt_common.object_poses(self.env)

    # ---- contacts
    def contacts(self) -> list[tuple[str, str]]:
        """(entity a, entity b) for every pair of collision bodies currently touching (positive impulse or
        penetration), from the last physics step; call after set_state + one zero-length step if needed."""
        out = []
        for c in self.env.scene.get_contacts():
            pts = c.points
            if any(p.separation < 1e-3 for p in pts):
                b0, b1 = c.bodies
                out.append((b0.entity.get_name(), b1.entity.get_name()))
        return out

    def close(self):
        if self.env is not None:
            self.env.close_env()
            self.env = None
