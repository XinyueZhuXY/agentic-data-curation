"""ALOHA sim scene for the failure analysis (gym-aloha 0.1.5 assets, dm_control/MuJoCo model).

Recorded demos (benchmarks/aloha/collect.py) and policy rollouts (benchmarks/aloha/eval.py --record) store
`states` = [time, qpos (nq), qvel (nv)] of the joint-space model named by the `model_file` attribute (an asset XML of
gym_aloha/assets, e.g. bimanual_viperx_insertion.xml). The model has no randomized geometry: a seed only places the
objects, and that is part of the recorded qpos, so one model per XML serves every episode.

The model is loaded from $ALOHA_ASSETS (the `assets/` folder of the ACT repository), from `aloha_assets/` next to
this file, or from an installed gym_aloha package. A grip site is added to each gripper (MjSpec), because the original model has none: it is the point the
scripted privileged code command, i.e. the end-effector models' mocap weld point, gripper_link + (0.1347, 0, -0.002) m
(computed from bimanual_viperx_end_effector_*.xml at qpos0).

Bimanual: SceneBase's "robot arm" fields describe the PRIMARY arm (``PRIMARY`` = "right": it grasps the cube / peg);
robot_parts() covers both arms (each arm's fingers -> "fingers", gripper subtree -> "hand", links -> "arm (<link>)").
"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import mujoco
import numpy as np

from .scene_base import BODY, GEOM, SceneBase

PRIMARY = "right"
ARM_JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
LOWER = np.array([-3.14158, -1.85005, -1.76278, -3.14158, -1.8675, -3.14158])
UPPER = np.array([3.14158, 1.25664, 1.6057, 3.14158, 2.23402, 3.14158])
GRIP_OFFSET = [0.1347, 0.0, -0.002]   # gripper_link frame -> the mocap weld point the scripted privileged code command


def assets_dir() -> Path:
    for cand in (os.environ.get("ALOHA_ASSETS"), Path(__file__).resolve().parent / "aloha_assets"):
        if cand and (Path(cand) / "scene.xml").is_file():
            return Path(cand)
    import importlib.util
    spec = importlib.util.find_spec("gym_aloha")
    if spec and spec.origin:
        return Path(spec.origin).parent / "assets"
    raise FileNotFoundError("ALOHA assets not found: set ALOHA_ASSETS or install gym-aloha")


def load_model(xml_name: str) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(assets_dir() / xml_name))
    for side in ("left", "right"):
        body = spec.body(f"vx300s_{side}/gripper_link")
        body.add_site(name=f"vx300s_{side}/grip_site", pos=GRIP_OFFSET, size=[0.005, 0, 0])
    return spec.compile()


class AlohaScene(SceneBase):
    def __init__(self, run_dir):
        super().__init__(run_dir)
        self.joint_lower, self.joint_upper = LOWER, UPPER
        self._where = {}          # (kind, seed) -> (file, group path)
        self._models = {}         # xml name -> model

    def _index(self, kind):
        files = [self.sources["demos"]] if kind == "demo" else [f for fs in self.sources["runs"].values() for f in fs]
        for fn in files:
            with h5py.File(fn, "r") as f:
                grp = f["data"] if "data" in f else f
                for k in grp:
                    self._where.setdefault((kind, int(grp[k].attrs["seed"])), (fn, grp[k].name))

    def _open(self, kind, seed):
        if not any(k[0] == kind for k in self._where):
            self._index(kind)
        fn, path = self._where[(kind, seed)]
        with h5py.File(fn, "r") as f:
            xml = f[path].attrs["model_file"]
        xml = xml.decode() if isinstance(xml, bytes) else str(xml)
        if xml not in self._models:
            self._models[xml] = load_model(xml)
        m = self._models[xml]
        if getattr(self, "model", None) is not m:
            self.model, self.data = m, mujoco.MjData(m)
            p = f"vx300s_{PRIMARY}/"
            self.arm_qpos = [int(m.jnt_qposadr[m.joint(p + j).id]) for j in ARM_JOINTS]
            self.finger_qpos = [int(m.jnt_qposadr[m.joint(p + j).id]) for j in ("left_finger", "right_finger")]
            names = self.names(GEOM, m.ngeom)
            self.left_finger_geoms = self._finger_geoms(PRIMARY, "left", names)
            self.right_finger_geoms = self._finger_geoms(PRIMARY, "right", names)

    def _finger_geoms(self, side, finger, names):
        """every geom of the finger's body (the named collision geom vx300s_<side>/10_<finger>_gripper_finger and
        its visual meshes)"""
        m = self.model
        body = m.body(f"vx300s_{side}/{finger}_finger_link").id
        return {i for i in range(m.ngeom) if m.geom_bodyid[i] == body}

    def set_state(self, state):
        m, d = self.model, self.data
        state = np.asarray(state, dtype=np.float64)
        d.time = state[0]
        d.qpos[:] = state[1:1 + m.nq]
        d.qvel[:] = state[1 + m.nq:1 + m.nq + m.nv]
        mujoco.mj_forward(m, d)

    def grip_site(self) -> int:
        return self.model.site(f"vx300s_{PRIMARY}/grip_site").id

    def gripper_opening_mm(self, side: str = PRIMARY) -> float:
        m, q = self.model, self.data.qpos
        a = q[m.jnt_qposadr[m.joint(f"vx300s_{side}/left_finger").id]]
        b = q[m.jnt_qposadr[m.joint(f"vx300s_{side}/right_finger").id]]
        return float(abs(a - b) * 1000.0)

    def robot_parts(self) -> dict[int, str]:
        m = self.model
        out = {}
        for side in ("left", "right"):
            root = m.body(f"vx300s_{side}").id
            hand_root = m.body(f"vx300s_{side}/gripper_link").id
            fingers = {m.body(f"vx300s_{side}/{f}_finger_link").id for f in ("left", "right")}

            def under(b, top):
                while b != 0:
                    if b == top:
                        return True
                    b = m.body_parentid[b]
                return False
            for g in range(m.ngeom):
                b = m.geom_bodyid[g]
                if not under(b, root):
                    continue
                out[g] = ("fingers" if b in fingers else "hand" if under(b, hand_root)
                          else f"arm ({side} {(self.name(BODY, b) or 'link').split('/')[-1]})")
        return out
