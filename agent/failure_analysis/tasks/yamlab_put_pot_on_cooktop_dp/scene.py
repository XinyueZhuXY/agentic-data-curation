"""SimScale PutPotOnCooktop (Isaac Sim / Isaac Lab, bimanual YAM) scene for the failure analysis package -- kinematic, no simulator.

The package reads simulators through a small MuJoCo-shaped surface (model.ngeom/nbody/nsite, geom_bodyid,
body_parentid/rootid, names, data.xpos/xmat/geom_xpos/geom_xmat/site_xpos/site_xmat/qpos, contacts() as id pairs).
Isaac Sim cannot be started per failure-analysis query, so this scene rebuilds poses from the recorded state alone: the 30-D
state of collect.py demos and eval.py recorded runs (pot pose, cooktop pose (7 each: position + quaternion wxyz,
world), left arm 6 joints + 2 finger joints, right arm 6 + 2) with YAM forward kinematics from SimScale's robot USD
(sim_adapters/backends/yamlab/kin.py; = the simulator's link poses to < 1e-6 m). Bodies: table, pot, cooktop, both
arms' bodies (`left_arm` (the root), `left_link_1` .. `left_link_6`, `left_left_finger`, `left_right_finger`, `right_...`).
Site `gripper0_grip_site` = the primary arm's (task.json "primary_arm", default right) finger-tip midpoint (kin.py
FINGER_TIP keypoints), oriented as link_6. Finger sets hold both arms' fingers (`pot.held` = by either hand).

contacts() is GEOMETRIC (no physics), from the objects' bounding boxes (asset_size.json of pot_033 / cooktop_033,
about the object's root): a finger touches the pot when its hand is closing (finger opening < 60 mm of 95) and its tip
is within 15 mm of the pot's (yawed) box (the wire handles stick out along its long side; `pot.held` = both fingers of
a hand); an object touches the table when its lowest point is within
8 mm of the table top; the pot touches the cooktop when its centre is over the cooktop's box (+2 cm) and its lowest
point is within 15 mm of the cooktop's top face. Lowest points = the root minus its rest height above the table at the
episode's first state.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .scene_base import BODY, GEOM, SITE, SceneBase

YAM = Path(os.environ.get("YAMLAB_ADAPTER") or Path(__file__).resolve().parents[4] / "benchmarks" / "yamlab")
DATA = Path(os.environ.get("YAMLAB_DATA", ""))   # SimScale's tasks_data/PutPotOnCooktop folder
ASSET = {"pot": "Pot/pot_033", "cooktop": "Cooktop/cooktop_033"}
SIZE = {"pot": (0.363568, 0.257876, 0.196894), "cooktop": (0.281962, 0.324120, 0.060472)}   # asset_size.json
TABLE_TOP = 0.7517
ARM_BODIES = ("arm", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6", "left_finger", "right_finger")
FINGERS = ("left_finger", "right_finger")


def load_kin():
    spec = importlib.util.spec_from_file_location("yamlab_kin", YAM.parents[1] / "sim_adapters" / "backends" / "yamlab" / "kin.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Model(SimpleNamespace):
    def body(self, name):
        return SimpleNamespace(id=self._names[BODY].index(name))

    def joint(self, name):
        raise KeyError(f"no joint {name} in this scene")


class Scene(SceneBase):
    def __init__(self, run_dir):
        super().__init__(run_dir)
        self.kin = kin = load_kin()
        self.bases = {a: kin.tf(*kin.BASES[a]) for a in ("left", "right")}
        self.fingerT = {k: (A, B) for k, (A, B) in kin._F.items()}
        self.size = {}
        for o, rel in ASSET.items():
            p = DATA / "objects" / rel / "asset_size.json"
            s = json.loads(p.read_text())["size"] if p.exists() else None
            self.size[o] = np.array([s["x"], s["y"], s["z"]] if s else SIZE[o], float)
        task = json.loads((Path(__file__).resolve().parent / "task.json").read_text())
        self.primary = task.get("primary_arm", "right")
        names = ["world", "table", "pot", "cooktop"]
        parent = [0, 0, 0, 0]
        for arm in ("left", "right"):
            for k, b in enumerate(ARM_BODIES):
                names.append(f"{arm}_{b}")
                parent.append(0 if k == 0 else (names.index(f"{arm}_link_6") if b in FINGERS else len(names) - 2))
        n = len(names)
        root = list(range(n))
        for i in range(n):
            r = i
            while parent[r] != 0:
                r = parent[r]
            root[i] = r
        self.model = _Model(ngeom=n, nbody=n, nsite=1, geom_bodyid=np.arange(n), body_parentid=np.asarray(parent),
                            body_rootid=np.asarray(root), _names={BODY: names, GEOM: names, SITE: ["gripper0_grip_site"]})
        self.data = SimpleNamespace(xpos=np.zeros((n, 3)), xmat=np.tile(np.eye(3).ravel(), (n, 1)),
                                    site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).ravel()[None].copy(), qpos=np.zeros(16))
        self.data.geom_xpos, self.data.geom_xmat = self.data.xpos, self.data.xmat
        self.names_ = names
        self.left_finger_geoms = {names.index(f"{a}_left_finger") for a in ("left", "right")}
        self.right_finger_geoms = {names.index(f"{a}_right_finger") for a in ("left", "right")}
        off = 0 if self.primary == "left" else 8
        self.arm_qpos, self.finger_qpos = list(range(off, off + 6)), [off + 6, off + 7]
        self.joint_lower, self.joint_upper = kin.LIMITS[:, 0].copy(), kin.LIMITS[:, 1].copy()
        self.data.xpos[1] = [0.6, 0.0, TABLE_TOP]
        self._rest = {"pot": self.size["pot"][2] / 2, "cooktop": self.size["cooktop"][2] / 2}
        self._tips = {}

    # ---- episodes
    def _find(self, kind, seed):
        import h5py
        if kind == "demo":
            with h5py.File(self.sources["demos"], "r") as f:
                for k in f["data"]:
                    g = f["data"][k]
                    if int(g.attrs.get("seed", -1)) == seed:
                        return dict(g.attrs), g["states"][()]
        else:
            for label, shards in (self.sources.get("runs") or {}).items():
                for p in shards:
                    with h5py.File(p, "r") as f:
                        if f"ep_{seed}" in f:
                            g = f[f"ep_{seed}"]
                            return dict(g.attrs), g["states"][()]
        raise KeyError(f"no {kind} episode with seed {seed}")

    def _open(self, kind, seed):
        _, states = self._find(kind, seed)
        s0 = np.asarray(states[0], float)
        self._rest = {"pot": float(s0[2] - TABLE_TOP), "cooktop": float(s0[9] - TABLE_TOP)}

    def set_state(self, state):
        s = np.asarray(state, float).reshape(-1)
        d, kin = self.data, self.kin
        for i, o in enumerate(("pot", "cooktop")):
            d.xpos[2 + i] = s[7 * i:7 * i + 3]
            d.xmat[2 + i] = kin.quat_to_mat(s[7 * i + 3:7 * i + 7]).ravel()
        for a, arm in enumerate(("left", "right")):
            q = s[14 + 8 * a:22 + 8 * a]
            base = self.bases[arm]
            Ts = [base] + kin.fk_links(q[:6], base)
            for k, b in enumerate(ARM_BODIES[:7]):
                j = self.names_.index(f"{arm}_{b}")
                d.xpos[j], d.xmat[j] = Ts[k][:3, 3], Ts[k][:3, :3].ravel()
            tips = []
            for fq, fn in zip(q[6:8], FINGERS):
                A, B = self.fingerT[fn]
                Tf = Ts[6] @ A @ kin._tx(fq) @ B
                j = self.names_.index(f"{arm}_{fn}")
                d.xpos[j], d.xmat[j] = Tf[:3, 3], Tf[:3, :3].ravel()
                tips.append((Tf @ np.r_[kin.FINGER_TIP[fn], 1.0])[:3])
            self._tips[arm] = tips
            if arm == self.primary:
                d.site_xpos[0] = (tips[0] + tips[1]) / 2
                d.site_xmat[0] = Ts[6][:3, :3].ravel()
        d.qpos[:] = s[14:30]
        self._state = s

    # ---- MuJoCo-shaped reads
    def name(self, obj, i):
        names = self.model._names.get(obj, [])
        return names[i] if 0 <= i < len(names) else ""

    def names(self, obj, n):
        return [self.name(obj, i) for i in range(n)]

    def _box_dist(self, o, p):
        """Distance (m) from point p to object o's box (0 inside)."""
        i = 2 + ("pot", "cooktop").index(o)
        R = self.data.xmat[i].reshape(3, 3)
        local = R.T @ (np.asarray(p) - self.data.xpos[i])
        return float(np.linalg.norm(np.maximum(np.abs(local) - self.size[o] / 2, 0.0)))

    def contacts(self):
        d, out = self.data, []
        pot, cook = d.xpos[2], d.xpos[3]
        bottom = {"pot": pot[2] - self._rest["pot"], "cooktop": cook[2] - self._rest["cooktop"]}
        for i, o in ((2, "pot"), (3, "cooktop")):
            if bottom[o] - TABLE_TOP < 0.008:
                out.append((1, i))
        Rc = d.xmat[3].reshape(3, 3)
        local = Rc.T @ (pot - cook)
        top = bottom["cooktop"] + self.size["cooktop"][2]
        if np.all(np.abs(local[:2]) < self.size["cooktop"][:2] / 2 + 0.02) and abs(bottom["pot"] - top) < 0.015:
            out.append((2, 3))
        for a, arm in enumerate(("left", "right")):
            tips = self._tips.get(arm)
            if not tips:
                continue
            opening = -float(d.qpos[8 * a + 6] + d.qpos[8 * a + 7]) * 1000.0
            if opening >= 60.0:          # an open hand straddling a handle touches nothing
                continue
            for fn, t in zip(FINGERS, tips):
                if self._box_dist("pot", t) < 0.015:
                    k = self.names_.index(f"{arm}_{fn}")
                    out.append((2, k))
        return out

    def gripper_opening_mm(self):
        """Primary hand: the two finger joints' travel from closed, in mm (0 closed .. 95 open)."""
        q = self.data.qpos
        return float(-(q[self.finger_qpos[0]] + q[self.finger_qpos[1]]) * 1000.0)

    def grip_site(self):
        return 0

    def robot_parts(self):
        out = {}
        for i, n in enumerate(self.names_):
            if not n.startswith(("left_", "right_")):
                continue
            arm, b = n.split("_", 1)
            out[i] = "fingers" if b in FINGERS else "hand" if b == "link_6" else f"arm ({n})"
        return out
