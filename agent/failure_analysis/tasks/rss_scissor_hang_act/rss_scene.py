"""RoboSimStudio (RSS) twin scenes (scissor hang): the twin's own native MuJoCo model of each episode.

Every RSS episode runs the twin's native MjModel (Newton keeps only handles): `core.randomize.materialize(seed)` of the
twin package builds (or reuses from its cache) that seed's scene.xml with the episode's shapes, sizes and poses. This
scene loads exactly that model. The recorded data hold no MuJoCo state; the failure analysis composes `states` per frame
(task.json "states_from") = [obs/state (14), the objects' recorded world poses (21)]:
  obs/state  [left arm joints (6), left gripper opening (0 closed .. 1 open), right arm joints (6), right gripper opening]
             as the policy reads them (with its sensor errors); fingers = opening x 0.0475 m (both finger joints)
  poses      per object [x y z qx qy qz qw] (world); free objects are placed at their pose, sliding parts (the tape's top
             drawer) at the joint value that puts them there; static parts (hook, board, drawer box) are the model's.
A finger counts as touching an object within 3 mm (finger geom margin): the recorded joints and openings carry
the policy's sensor noise, which otherwise makes a held object flicker in and out of the grasp. Velocities are zero and parts that are not recorded (the scissors' hinge, the tape's bottom drawer) keep the episode's
initial value. Both arms are robot; `hands` tells them apart (`gripper` = left arm, `gripper_right` = right arm); arm
joints and limits are both arms' (left 6, then right 6).
Needs the RSS interpreter (mujoco, trimesh, shapely, cv2) and $FTD_SL (the self-learning tree holding the twins).
"""
from __future__ import annotations

import fcntl
import importlib
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

from .scene_base import BODY, SceneBase

ARMS = ("left", "right")
FINGER_OPEN = 0.0475
FINGER_MARGIN = 0.003      # a finger counts as touching within 3 mm: the recorded openings carry the policy's sensor errors
HAND_NAMES = {"left": "gripper", "right": "gripper_right"}


class RssScene(SceneBase):
    TWIN = ""                 # the twin package under $FTD_SL (it holds core/randomize.py)
    OBJECTS: tuple = ()       # recorded objects, in the order of the recorded poses
    CACHE = 4                 # models kept open

    def __init__(self, run_dir):
        super().__init__(run_dir)
        sl = Path(os.environ.get("FTD_SL", ""))
        self.twin_root = sl / self.TWIN
        if not (self.twin_root / "core" / "randomize.py").is_file():
            raise RuntimeError(f"no RSS twin at {self.twin_root} (set FTD_SL)")
        if str(self.twin_root) not in sys.path:
            sys.path.insert(0, str(self.twin_root))
        self.randomize = importlib.import_module("core.randomize")
        self._models: dict[int, tuple] = {}

    # ---- episodes
    def _materialize(self, seed: int):
        locks = self.twin_root / "core" / "run" / "dr_locks"     # the twin's own per-seed lock (the task's sample())
        locks.mkdir(parents=True, exist_ok=True)
        with (locks / f"{seed}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            xml, draws = self.randomize.materialize(seed, profile="realistic")
        return xml, draws

    def _open(self, kind, seed):
        if seed not in self._models:
            xml, draws = self._materialize(seed)
            m = mujoco.MjModel.from_xml_path(str(xml))
            if len(self._models) >= self.CACHE:
                self._models.pop(next(iter(self._models)))
            self._models[seed] = (m, draws)
        m, draws = self._models[seed]
        if getattr(self, "model", None) is not m:
            self.model, self.data = m, mujoco.MjData(m)
            self._robot()
            self._objects(draws)

    def _robot(self):
        m = self.model
        jq = lambda n: int(m.jnt_qposadr[m.joint(n).id])
        self.arm_by_side = {s: [jq(f"{s}_joint{i}") for i in range(1, 7)] for s in ARMS}
        self.fingers_by_side = {s: [jq(f"{s}_joint7"), jq(f"{s}_joint8")] for s in ARMS}
        self.arm_qpos = self.arm_by_side["left"] + self.arm_by_side["right"]
        self.finger_qpos = self.fingers_by_side["left"]
        self.finger_qpos_by_hand = {HAND_NAMES[s]: self.fingers_by_side[s] for s in ARMS}
        rng = np.array([m.jnt_range[m.joint(f"{s}_joint{i}").id] for s in ARMS for i in range(1, 7)])
        self.joint_lower, self.joint_upper = rng[:, 0], rng[:, 1]
        bn = self.names(BODY, m.nbody)
        tip = lambda s, f: {g for g in range(m.ngeom) if bn[m.geom_bodyid[g]] == f"{s}_tip_{f}"}
        self.hands = {HAND_NAMES[s]: (tip(s, "left"), tip(s, "right")) for s in ARMS}
        self.left_finger_geoms = set().union(*(h[0] for h in self.hands.values()))
        self.right_finger_geoms = set().union(*(h[1] for h in self.hands.values()))
        m.geom_margin[sorted(self.left_finger_geoms | self.right_finger_geoms)] = FINGER_MARGIN

    def _objects(self, draws):
        """per task: how each recorded object pose is written (see Scene in scene.py)"""
        self.base_qpos = self.data.qpos.copy()

    def place(self, name: str, pos: np.ndarray, quat_xyzw: np.ndarray) -> None:
        raise NotImplementedError

    def set_state(self, state):
        m, d = self.model, self.data
        s = np.asarray(state, dtype=np.float64)
        d.qpos[:] = self.base_qpos
        for k, side in enumerate(ARMS):
            d.qpos[self.arm_by_side[side]] = s[7 * k:7 * k + 6]
            d.qpos[self.fingers_by_side[side]] = float(np.clip(s[7 * k + 6], 0.0, 1.0)) * FINGER_OPEN
        for i, name in enumerate(self.OBJECTS):
            p = s[14 + 7 * i:21 + 7 * i]
            self.place(name, p[:3], p[3:7])
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)

    # ---- robot description
    def grip_site(self) -> int:
        return self.model.site("left_grasp_site").id

    def hand_opening_mm(self, hand: str) -> float:
        """finger gap of one hand (mm): both finger joints open positively, so the gap is their sum"""
        fq = self.finger_qpos_by_hand[hand]
        return float(sum(self.data.qpos[i] for i in fq) * 1000.0)

    def gripper_opening_mm(self) -> float:
        return self.hand_opening_mm("gripper")

    def robot_parts(self):
        """left arm: 'fingers' | 'hand' | 'arm (linkN)'; right arm: 'right fingers' | 'right hand' | 'right arm (linkN)'"""
        m = self.model
        bn = self.names(BODY, m.nbody)
        out = {}
        for g in range(m.ngeom):
            name = bn[m.geom_bodyid[g]]
            side = next((s for s in ARMS if name.startswith(s + "_")), None)
            if side is None:
                continue
            part = name[len(side) + 1:]
            label = ("fingers" if part.startswith("tip_") else "hand" if part == "gripper"
                     else "arm (base)" if part == "base" else f"arm ({part})")
            out[g] = label if side == "left" else f"right {label}"
        return out


def free_qpos(d, m, joint: str, pos, quat_xyzw) -> None:
    """write a free joint's qpos from a world pose (quaternion x y z w -> MuJoCo's w x y z)"""
    a = int(m.jnt_qposadr[m.joint(joint).id])
    q = np.asarray(quat_xyzw, dtype=np.float64)
    n = np.linalg.norm(q)
    d.qpos[a:a + 3] = pos
    d.qpos[a + 3:a + 7] = (q[3], q[0], q[1], q[2]) / (n if n > 0 else 1.0)
