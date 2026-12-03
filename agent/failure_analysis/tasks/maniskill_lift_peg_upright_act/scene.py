"""ManiSkill3 (mani_skill 3.0.0b15, SAPIEN CPU PhysX) scene for the failure analysis package: LiftPegUpright-v1, Panda.

The package reads simulators through a small MuJoCo-shaped surface (model.ngeom/nbody/nsite, geom_bodyid,
body_parentid/rootid, names, data.xpos/xmat/geom_xpos/geom_xmat/site_xpos/site_xmat/qpos, contacts() as id pairs).
This scene builds it from the episode's own env (`gym.make("LiftPegUpright-v1", obs_mode="state", ...)`,
`reset(seed)`): one "body" (= one "geom") per robot link (`panda_link0` .. `panda_hand`, `panda_hand_tcp`,
`panda_leftfinger`, `panda_rightfinger`) and per actor (`peg`, `table-workspace`, ...), and one site:
`gripper0_grip_site` (the robot's TCP, `agent.tcp`). The peg is followed at its centre (body `peg`; its long axis is
the body's x axis, 0.24 m; success = that axis within 0.08 rad of vertical and the centre 0.12 m +- 5 mm above the table).

set_state(state): `state` = the flat simulator state the demos and recorded runs store (57 numbers: peg,
table-workspace (13 each), then the robot (31)); written with set_state_dict, poses read back. contacts():
one physics step from that state (PhysX reports contacts only after a step), contact pairs with separation < 1 mm,
then the state is written back. Fingers: `panda_leftfinger` / `panda_rightfinger`; opening = sum of the two finger
joints (0 .. 80 mm).
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

from .scene_base import BODY, GEOM, SITE, SceneBase

ENV_ID = "LiftPegUpright-v1"
SITES = ["gripper0_grip_site"]
SEPARATION = 1e-3


def quat_wxyz_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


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
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401
        self.env = gym.make(ENV_ID, obs_mode="state", control_mode="pd_ee_delta_pose", reward_mode="sparse",
                            sim_backend="cpu", reconfiguration_freq=1, max_episode_steps=100)
        self._contacts = None

    # ---- episodes
    def _open(self, kind, seed):
        import torch
        self.env.reset(seed=int(seed))
        u = self.u = self.env.unwrapped
        robot = u.agent.robot
        links = robot.get_links()
        names = ["world"] + [l.name for l in links]
        parent = [0] * len(names)
        for i, l in enumerate(links):
            pl = l.joint.parent_link if l.joint is not None else None
            parent[1 + i] = names.index(pl.name) if pl is not None else 0
        self._links = [(1 + i, l) for i, l in enumerate(links)]
        self._actors = []
        self._entity_id = {l.name: 1 + i for i, l in enumerate(links)}   # SAPIEN entity name -> body id
        for key, actor in u.scene.actors.items():
            short = key[:-2] if key.endswith("_0") else key
            names.append(short)
            parent.append(0)
            self._actors.append((len(names) - 1, actor))
            for obj in actor._objs:
                self._entity_id[obj.name] = len(names) - 1
        n = len(names)
        root = list(range(n))
        for i in range(n):
            r = i
            while parent[r] != 0:
                r = parent[r]
            root[i] = r
        self.model = _Model(ngeom=n, nbody=n, nsite=len(SITES), geom_bodyid=np.arange(n), body_parentid=np.array(parent),
                            body_rootid=np.array(root), _names={BODY: names, GEOM: names, SITE: list(SITES)})
        self.data = SimpleNamespace(xpos=np.zeros((n, 3)), xmat=np.tile(np.eye(3).ravel(), (n, 1)),
                                    site_xpos=np.zeros((len(SITES), 3)), site_xmat=np.tile(np.eye(3).ravel(), (len(SITES), 1)),
                                    qpos=np.zeros(_np(robot.get_qpos()).shape[-1]))
        self.data.geom_xpos, self.data.geom_xmat = self.data.xpos, self.data.xmat
        self.left_finger_geoms = {names.index("panda_leftfinger")}
        self.right_finger_geoms = {names.index("panda_rightfinger")}
        self.arm_qpos, self.finger_qpos = list(range(7)), [7, 8]
        lim = _np(robot.get_qlimits())[0]
        self.joint_lower, self.joint_upper = lim[:7, 0].copy(), lim[:7, 1].copy()
        # the flat state layout (ms3_to_demo.flat_states): actors then articulations, names sorted
        sd = u.get_state_dict()
        self._layout = [(kind_, name, int(_np(sd[kind_][name]).shape[-1]))
                        for kind_ in ("actors", "articulations") for name in sorted(sd.get(kind_, {}))]
        self._torch = torch
        self._contacts = None
        self._state = None

    def _write(self, state):
        torch = self._torch
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        d, i = {"actors": {}, "articulations": {}}, 0
        for kind_, name, k in self._layout:
            d[kind_][name] = torch.from_numpy(s[i:i + k].copy())[None]
            i += k
        assert i == len(s), (i, len(s))
        self.u.set_state_dict(d)

    def set_state(self, state):
        self._write(state)
        self._state = state
        u, d = self.u, self.data
        for i, l in self._links:
            p = _np(l.pose.raw_pose)[0]
            d.xpos[i], d.xmat[i] = p[:3], quat_wxyz_mat(p[3:7]).ravel()
        for i, a in self._actors:
            p = _np(a.pose.raw_pose)[0]
            d.xpos[i], d.xmat[i] = p[:3], quat_wxyz_mat(p[3:7]).ravel()
        for j, pose in enumerate((u.agent.tcp.pose,)):
            p = _np(pose.raw_pose)[0]
            d.site_xpos[j], d.site_xmat[j] = p[:3], quat_wxyz_mat(p[3:7]).ravel()
        d.qpos[:] = _np(u.agent.robot.get_qpos())[0]
        self._contacts = None

    # ---- MuJoCo-shaped reads
    def name(self, obj, i):
        names = self.model._names.get(obj, [])
        return names[i] if 0 <= i < len(names) else ""

    def names(self, obj, n):
        return [self.name(obj, i) for i in range(n)]

    def contacts(self):
        if self._contacts is None:
            px = self.u.scene.px
            px.step()
            out = set()
            for c in px.get_contacts():
                if not c.points or min(pt.separation for pt in c.points) >= SEPARATION:
                    continue
                a = self._entity_id.get(c.bodies[0].entity.name)
                b = self._entity_id.get(c.bodies[1].entity.name)
                if a is not None and b is not None and a != b:
                    out.add((min(a, b), max(a, b)))
            self._write(self._state)   # undo the step
            self._contacts = sorted(out)
        return self._contacts

    def gripper_opening_mm(self):
        q = self.data.qpos
        return float((q[7] + q[8]) * 1000.0)

    def grip_site(self):
        return 0
