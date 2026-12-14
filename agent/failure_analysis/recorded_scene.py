"""Scenes whose recorded episodes carry their MuJoCo model (attribute `model_file`) and flat states [time, qpos, qvel, ...].

A task's scene.py subclasses RecordedScene and names its tracked hand (`robot_layout`). `local_assets` points the mesh and
texture files of a model recorded on another machine at the simulator packages installed here."""
from __future__ import annotations

import importlib.util
import os
import re

import h5py
import mujoco
import numpy as np

from .scene_base import BODY, GEOM, SceneBase

ASSETS = {"robosuite": "models/assets", "dexmimicgen": "models/assets", "robocasa": "models/assets",
          "gymnasium_robotics": "envs/assets"}   # package -> its asset folder
PANDA_LIMITS = np.array([[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698], [-2.8973, 2.8973],
                         [-0.0175, 3.7525], [-2.8973, 2.8973]])


def local_assets(xml: str) -> str:
    """The model with every asset folder that does not exist here replaced by the installed package's."""
    for package, sub in ASSETS.items():
        folders = set(re.findall(rf'"([^"]*?/{package}/{sub})/', xml))
        missing = [f for f in folders if not os.path.isdir(f)]
        spec = importlib.util.find_spec(package) if missing else None
        if spec is not None and spec.submodule_search_locations:
            here = os.path.join(list(spec.submodule_search_locations)[0], sub)
            for f in missing:
                xml = xml.replace(f'"{f}/', f'"{here}/')
    return xml


def without_textures(xml: str) -> str:
    """The model without its textures, which only rendering uses and which take most of its loading time and memory."""
    xml = re.sub(r"<texture\b[^>]*/>", "", xml)
    return re.sub(r'(<material\b[^>]*?) texture="[^"]*"', r"\1", xml)


class RecordedScene(SceneBase):
    GRIP_SITE = ""          # the tracked hand's grip site
    ARM = ()                # its arm's joints
    ARM_LIMITS = None       # their ranges (None: the model's)
    FINGER_JOINTS = ()      # the joints `gripper_opening_mm` reads
    textures = False        # load them too (the visibility report, which renders images, sets this)

    def __init__(self, run_dir):
        super().__init__(run_dir)
        self._where = {}          # (kind, seed) -> (file, group path)
        self._xml = None          # the model opened last

    def finger_side(self, geom: str, body: str) -> str | None:
        """"left" / "right" for a geom of the tracked hand's two opposing sides (parallel gripper: its fingers; dexterous
        hand: the thumb / the other fingers), else None."""
        raise NotImplementedError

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
        xml = xml.decode() if isinstance(xml, bytes) else xml
        if xml == self._xml:
            return
        source = local_assets(xml)
        m = mujoco.MjModel.from_xml_string(source if self.textures else without_textures(source))
        self._xml, self.model, self.data = xml, m, mujoco.MjData(m)
        arm = [m.joint(n).id for n in self.ARM]
        self.arm_qpos = [int(m.jnt_qposadr[j]) for j in arm]
        limits = m.jnt_range[arm] if self.ARM_LIMITS is None else self.ARM_LIMITS
        self.joint_lower, self.joint_upper = limits[:, 0], limits[:, 1]
        self.finger_qpos = [int(m.jnt_qposadr[m.joint(n).id]) for n in self.FINGER_JOINTS]
        geoms, bodies = self.names(GEOM, m.ngeom), self.names(BODY, m.nbody)
        side = [self.finger_side(g or "", bodies[int(m.geom_bodyid[i])] or "") for i, g in enumerate(geoms)]
        self.left_finger_geoms = {i for i, s in enumerate(side) if s == "left"}
        self.right_finger_geoms = {i for i, s in enumerate(side) if s == "right"}

    def set_state(self, state):
        m, d = self.model, self.data
        d.time = state[0]
        d.qpos[:] = state[1:1 + m.nq]
        d.qvel[:] = state[1 + m.nq:1 + m.nq + m.nv]
        mujoco.mj_forward(m, d)

    def grip_site(self) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.GRIP_SITE)


class DexterousHandScene(RecordedScene):
    """The tracked hand is dexterous: the opening is 100 x (1 - mean finger curl / 1.5 rad), 0 = curled, 100 = open."""
    THUMB = ""              # name prefix of the thumb's bodies
    FINGERS = ()            # name prefixes of the other fingers' bodies

    def finger_side(self, geom, body):
        return "left" if body.startswith(self.THUMB) else "right" if body.startswith(tuple(self.FINGERS)) else None

    def gripper_opening_mm(self) -> float:
        curl = float(np.mean([self.data.qpos[i] for i in self.finger_qpos]))
        return float(np.clip(100.0 * (1.0 - curl / 1.5), 0.0, 100.0))
