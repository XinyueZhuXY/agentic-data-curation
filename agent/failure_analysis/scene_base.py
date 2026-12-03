"""What the failure analysis needs from a task's simulator: rebuild the scene of a recorded episode, replay its
recorded states, and say which parts of the model are the robot.

Every simulator read in this package goes through a Scene. A task provides ``scene.py`` with a class
``Scene(SceneBase)`` that implements ``_open`` and ``set_state`` and fills the robot fields below; the
rest of the package never imports a simulator wrapper. Ids refer to the model of the episode opened last;
``generation`` changes whenever a new model is loaded, so readers re-resolve their ids.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

GEOM, BODY, SITE, JOINT = (mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_SITE,
                           mujoco.mjtObj.mjOBJ_JOINT)


class SceneBase:
    model: mujoco.MjModel
    data: mujoco.MjData
    # the robot arm that manipulates the task's objects (indices into the current model)
    arm_qpos: list[int]                 # its arm joints' qpos addresses
    finger_qpos: list[int]              # its finger joints' qpos addresses
    joint_lower: np.ndarray             # its arm joint limits (rad)
    joint_upper: np.ndarray
    left_finger_geoms: set[int]         # the geoms of each of its two fingers
    right_finger_geoms: set[int]

    def __init__(self, run_dir: str | Path):
        """run_dir/sources.json names the recorded files: {"demos": path, "runs": {label: [shard paths]}}."""
        self.run_dir = Path(run_dir)
        src = self.run_dir / "sources.json"
        self.sources = json.loads(src.read_text()) if src.exists() else {}
        self.generation = 0
        self._key = None

    # ---- to implement per task
    def _open(self, kind: str, seed: int) -> None:
        """Build self.model/self.data for one recorded episode. kind: 'demo' (a demonstration) or 'policy' (a policy run)."""
        raise NotImplementedError

    def set_state(self, state: np.ndarray) -> None:
        """Write one recorded state into self.data and run forward kinematics + collision detection."""
        raise NotImplementedError

    # ---- shared
    def open(self, kind: str, seed: int) -> None:
        if self._key != (kind, int(seed)):
            model = getattr(self, "model", None)
            self._open(kind, int(seed))
            self._key = (kind, int(seed))
            if self.model is not model:
                self.generation += 1

    def open_any(self) -> None:
        """Make sure some model is loaded (the first demo's), e.g. to resolve names before any episode."""
        if getattr(self, "model", None) is None:
            import h5py
            with h5py.File(self.sources["demos"], "r") as f:
                g = f["data"]
                first = min(g, key=lambda k: int(k.rsplit("_", 1)[1]))
                seed = int(g[first].attrs["seed"])
            self.open("demo", seed)

    def name(self, obj, i: int) -> str:
        return mujoco.mj_id2name(self.model, obj, i) or ""

    def names(self, obj, n: int) -> list[str]:
        return [self.name(obj, i) for i in range(n)]

    def contacts(self):
        """(geom1, geom2) of every active contact"""
        d = self.data
        return [(int(d.contact[c].geom1), int(d.contact[c].geom2)) for c in range(d.ncon)]

    def gripper_opening_mm(self) -> float:
        q = self.data.qpos
        f = [q[i] for i in self.finger_qpos]
        return float(abs(f[0] - f[-1]) * 1000.0) if f else 0.0

    def grip_site(self) -> int:
        """the site whose frame is the hand (the 'gripper' entity's frame when it names a site)"""
        return next(i for i, n in enumerate(self.names(SITE, self.model.nsite)) if n.endswith("grip_site"))

    def robot_parts(self) -> dict[int, str]:
        """geom -> 'fingers' | 'hand' | 'arm (<link>)' for every robot geom. Default: the robot is every body in
        the fingers' kinematic tree; the hand is the subtree of the two fingers' lowest common ancestor."""
        m = self.model
        fingers = self.left_finger_geoms | self.right_finger_geoms
        root = m.body_rootid[m.geom_bodyid[next(iter(fingers))]]
        robot_bodies = {b for b in range(m.nbody) if m.body_rootid[b] == root}

        def chain(b):
            out = []
            while b != 0:
                out.append(b); b = m.body_parentid[b]
            return out
        a = chain(m.geom_bodyid[next(iter(self.left_finger_geoms))])
        b = chain(m.geom_bodyid[next(iter(self.right_finger_geoms))])
        base = next(x for x in a if x in set(b))
        hand = {x for x in robot_bodies if base in chain(x)}
        out = {}
        for g in range(m.ngeom):
            body = m.geom_bodyid[g]
            if body in robot_bodies:
                out[g] = ("fingers" if g in fingers else "hand" if body in hand
                          else f"arm ({(self.name(BODY, body) or 'link').split('_')[-1]})")
        return out
