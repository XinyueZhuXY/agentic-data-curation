"""VABAR (RoboSimStudio / Newton) scene for the failure analysis package: tool_hanging, one work arm (YAM left).

The package reads simulators through a small MuJoCo-shaped surface (model.ngeom/nbody/nsite, geom_bodyid,
body_parentid/rootid, names, data.xpos/xmat/geom_xpos/geom_xmat/site_xpos/site_xmat/qpos, contacts() as id pairs).
This scene builds that surface from a single-world VABAR env of the episode (`Env(task).reset(seed)`, seed = VABAR
episode id): one "body" (= one "geom") per robot link and free object (Newton bodies, short names: `left_link_6`,
`scissors_1`, ...) plus one per static fixture (`pegboard`, `scissor_hook_1`, `table`, at their fixed poses), and
one site, `gripper0_grip_site`, at the work arm's TCP (the embodiment's own `left/ee_pose`).

set_state(state): `state` = the recorded joint_q (arm coordinates, then each free object's x y z qx qy qz qw; demos
and runs store it every 6 control steps); forward kinematics, then contacts by Newton's collision detection on that
state alone (no physics step), mapped from shapes to the bodies above. Fingers: the work arm's two finger links; the
gripper opening is the work arm's finger coordinate (0 closed .. 47.5 mm open per finger) x 2.
Needs VABAR's interpreter and a GPU (the failure analysis runs on the GPU machine: FAILURE_ANALYSIS_CUDA / CUDA_VISIBLE_DEVICES).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .scene_base import BODY, GEOM, SITE, SceneBase

TASK = os.environ.get("VABAR_TASK", "tool_hanging/scissors_level1")
WORK_ARM = "left"


def quat_xyzw_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class _Model(SimpleNamespace):
    def body(self, name):
        return SimpleNamespace(id=self._names[BODY].index(name))

    def joint(self, name):
        raise KeyError(f"no joint {name} in this scene")


class Scene(SceneBase):
    def __init__(self, run_dir):
        super().__init__(run_dir)
        if os.environ.get("FAILURE_ANALYSIS_CUDA") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
            os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["FAILURE_ANALYSIS_CUDA"]
        import vabar
        vabar.install()
        from robosimstudio_bench.envs.env import Env
        self.env = Env(TASK, renderer="tiled")
        task = json.loads((Path(__file__).resolve().parent / "task.json").read_text())
        self.task_name = task.get("env_name", TASK)
        self._built = False

    # ---- episodes
    def _build(self):
        """The name/id surface: the same for every episode of one task (one model)."""
        import newton  # noqa: F401
        from robosimstudio.record.capture import capture_manifest
        e = self.env
        man = capture_manifest(e)
        m = e.model
        labels = [str(b).split("/")[-1] for b in m.body_label]
        nb = len(labels)
        statics = [n for n, ent in man["entities"].items() if ent.get("static")]
        names = ["world"] + labels + statics
        n = len(names)
        parent = np.zeros(n, dtype=int)
        bp = getattr(m, "body_parent", None)
        jp = m.joint_parent.numpy() if hasattr(m, "joint_parent") else None
        jc = m.joint_child.numpy() if hasattr(m, "joint_child") else None
        if jp is not None and jc is not None:   # parent link of each body through its joint (world = -1 -> 0)
            for j in range(len(jc)):
                c, pr = int(jc[j]), int(jp[j])
                if 0 <= c < nb:
                    parent[1 + c] = 0 if pr < 0 else 1 + pr
        root = np.arange(n)
        for i in range(n):
            r = i
            while parent[r] != 0:
                r = parent[r]
            root[i] = r
        # shapes -> scene body ids: entities' own shapes first (statics have no Newton body), else the shape's body
        self._shape_body = {}
        sb = m.shape_body.numpy()
        for name, ent in man["entities"].items():
            for s in ent.get("shapes", []):
                self._shape_body[int(s)] = names.index(name) if name in names else None
        for s in range(len(sb)):
            if s not in self._shape_body and int(sb[s]) >= 0:
                self._shape_body[s] = 1 + int(sb[s])
        arm = man["arms"][WORK_ARM]
        fingers = [1 + int(g[0]["body"]) for g in arm["finger_groups"]]
        self._static_pose = {}
        for name in statics:
            x = man["entities"][name].get("xform_xyzw")
            if x:
                self._static_pose[names.index(name)] = (np.asarray(x[:3]), quat_xyzw_mat(x[3:7]))
        self._nb = nb
        self.model = _Model(ngeom=n, nbody=n, nsite=1, geom_bodyid=np.arange(n), body_parentid=parent,
                            body_rootid=root, _names={BODY: names, GEOM: names, SITE: ["gripper0_grip_site"]})
        q0 = e.state.joint_q.numpy()
        self.data = SimpleNamespace(xpos=np.zeros((n, 3)), xmat=np.tile(np.eye(3).ravel(), (n, 1)),
                                    site_xpos=np.zeros((1, 3)), site_xmat=np.eye(3).ravel()[None].copy(),
                                    qpos=np.zeros(len(q0)))
        self.data.geom_xpos, self.data.geom_xmat = self.data.xpos, self.data.xmat
        self.left_finger_geoms, self.right_finger_geoms = {fingers[0]}, {fingers[1]}
        self.arm_qpos = [int(c) for c in arm["arm_coords"]]
        self.finger_qpos = [int(c) for c in arm["gripper_coords"]]
        lo, hi = m.joint_limit_lower.numpy(), m.joint_limit_upper.numpy()
        self.joint_lower = np.asarray([lo[int(d)] for d in arm["arm_dofs"]])
        self.joint_upper = np.asarray([hi[int(d)] for d in arm["arm_dofs"]])
        self._robot_bodies = {1 + b for b in range(nb) if labels[b].startswith(("left_", "right_"))}
        self._built = True

    def _open(self, kind, seed):
        self.env.reset(int(seed))
        if not self._built:
            self._build()

    def set_state(self, state):
        import newton
        e = self.env
        q = np.asarray(state, dtype=np.float32)
        e.state.joint_q.assign(q)
        newton.eval_fk(e.model, e.state.joint_q, e.state.joint_qd, e.state)
        d = self.data
        bq = e.state.body_q.numpy()
        for b in range(self._nb):
            d.xpos[1 + b] = bq[b, :3]
            d.xmat[1 + b] = quat_xyzw_mat(bq[b, 3:7]).ravel()
        for i, (p, r) in self._static_pose.items():
            d.xpos[i], d.xmat[i] = p, r.ravel()
        ee = np.asarray(e.scene.embodiment.observe(e.state)[f"{WORK_ARM}/ee_pose"], dtype=float)
        d.site_xpos[0] = ee[:3]
        d.site_xmat[0] = quat_xyzw_mat(ee[3:7]).ravel()
        d.qpos[:] = q
        self._contacts = None

    # ---- MuJoCo-shaped reads
    def name(self, obj, i):
        names = self.model._names.get(obj, [])
        return names[i] if 0 <= i < len(names) else ""

    def names(self, obj, n):
        return [self.name(obj, i) for i in range(n)]

    def contacts(self):
        if self._contacts is None:
            c = self.env.model.collide(self.env.state)
            k = int(c.rigid_contact_count.numpy()[0])
            s0, s1 = c.rigid_contact_shape0.numpy()[:k], c.rigid_contact_shape1.numpy()[:k]
            out = set()
            for a, b in zip(s0, s1):
                x, y = self._shape_body.get(int(a)), self._shape_body.get(int(b))
                if x is not None and y is not None and x != y:
                    out.add((x, y))
            self._contacts = sorted(out)
        return self._contacts

    def gripper_opening_mm(self):
        return float(2000.0 * self.data.qpos[self.finger_qpos[0]])

    def grip_site(self):
        return 0

    def robot_parts(self):
        fingers = self.left_finger_geoms | self.right_finger_geoms
        out = {}
        for b in self._robot_bodies:
            nm = self.model._names[BODY][b]
            out[b] = "fingers" if b in fingers else "hand" if nm.endswith("link_6") else f"arm ({nm})"
        return out
