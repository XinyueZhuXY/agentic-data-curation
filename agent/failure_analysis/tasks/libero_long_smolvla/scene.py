"""LIBERO-10 scene (LIBERO on robosuite 1.4; recordings from benchmarks/libero/collect.py and eval.py --record).
Every recorded episode carries its MuJoCo model (`model_file`, the robosuite XML) and `states` = [time, qpos, qvel]
(robosuite's flattened sim state). One model per episode: LIBERO places objects per scene seed / init state, and the
10 tasks use 6 different scenes. Robot: one Panda, robosuite 1.4 names (`robot0_joint1..7`, fingers
`gripper0_finger{1,2}*`, finger joints `gripper0_finger_joint{1,2}`, grip site `gripper0_grip_site`).
The recorded XML names mesh/texture files by absolute path on the recording machine; they are rewritten to
this machine's robosuite 1.4 assets ($ROBOSUITE_ASSETS) and LIBERO assets ($LIBERO_ASSETS)."""
from __future__ import annotations

import os
import re

import h5py
import mujoco
import numpy as np

from .scene_base import GEOM, SceneBase

def _package_dir(module: str, sub: str) -> str:
    import importlib.util
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        spec = None
    return os.path.join(os.path.dirname(spec.origin), sub) if spec and spec.origin else ""


ROBOSUITE_ASSETS = os.environ.get("ROBOSUITE_ASSETS") or _package_dir("robosuite", "models/assets")
LIBERO_ASSETS = os.environ.get("LIBERO_ASSETS") or _package_dir("libero.libero", "assets")
RS_PATH = re.compile(r'"[^"]*?/robosuite/models/assets/')
LB_PATH = re.compile(r'"[^"]*?/(?:\.cache/libero/assets|libero/libero/assets)/')
PANDA_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
PANDA_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


class Scene(SceneBase):
    def __init__(self, run_dir):
        super().__init__(run_dir)
        self.joint_lower, self.joint_upper = PANDA_LOWER, PANDA_UPPER
        self._where, self._models = {}, {}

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
            local = LB_PATH.sub(f'"{LIBERO_ASSETS}/', RS_PATH.sub(f'"{ROBOSUITE_ASSETS}/', xml))
            self._models[xml] = mujoco.MjModel.from_xml_string(local)
        m = self._models[xml]
        if getattr(self, "model", None) is not m:
            self.model, self.data = m, mujoco.MjData(m)
            jid = lambda n: m.joint(n).id
            self.arm_qpos = [int(m.jnt_qposadr[jid(f"robot0_joint{i}")]) for i in range(1, 8)]
            self.finger_qpos = [int(m.jnt_qposadr[jid(f"gripper0_finger_joint{i}")]) for i in (1, 2)]
            names = self.names(GEOM, m.ngeom)
            self.left_finger_geoms = {i for i, g in enumerate(names) if g.startswith("gripper0_finger1")}
            self.right_finger_geoms = {i for i, g in enumerate(names) if g.startswith("gripper0_finger2")}

    def set_state(self, state):
        m, d = self.model, self.data
        state = np.asarray(state, dtype=np.float64)
        d.time = state[0]
        d.qpos[:] = state[1:1 + m.nq]
        d.qvel[:] = state[1 + m.nq:1 + m.nq + m.nv]
        mujoco.mj_forward(m, d)
