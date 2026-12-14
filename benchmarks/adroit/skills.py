"""Hand shapes, motion and scene state of Adroit Door, used by the GaP connector (gap_connector.py).

The hand's pose is the pose of its palm site `S_grasp` (4x4, world frame). Every actuator is a position servo. The arm and
wrist joints that reach a palm pose come from inverse kinematics, and the actuator targets that hold them include gravity
compensation, so programs work in palm poses and finger joint angles only."""
from __future__ import annotations

import mujoco
import numpy as np

from benchmarks.adroit.env import N_ROBOT, OPEN_ANGLE
from benchmarks.gap_common import sim_state as sim
from benchmarks.gap_common.geometry import mat_to_axisangle

ARM_WRIST = ["ARTz", "ARRx", "ARRy", "ARRz", "WRJ1", "WRJ0"]   # arm: slide, then three rotations
FINGERS = ["FFJ3", "FFJ2", "FFJ1", "FFJ0", "MFJ3", "MFJ2", "MFJ1", "MFJ0", "RFJ3", "RFJ2", "RFJ1", "RFJ0",
           "LFJ4", "LFJ3", "LFJ2", "LFJ1", "LFJ0", "THJ4", "THJ3", "THJ2", "THJ1", "THJ0"]
NW = len(ARM_WRIST)
TIPS = {"index": "S_fftip", "middle": "S_mftip", "ring": "S_rftip", "little": "S_lftip", "thumb": "S_thtip"}
PALM = "S_grasp"


def _shape(**joints):
    """Finger joint targets (radians) in the order of FINGERS; joints left out are 0."""
    return np.array([joints.get(j, 0.0) for j in FINGERS])


# J3 (LFJ3): spread; J2, J1, J0: knuckle, middle and tip flexion; THJ4, THJ3: thumb rotation and abduction
SHAPES = {
    "open": _shape(THJ3=0.2),
    "power": _shape(FFJ2=1.3, FFJ1=1.4, FFJ0=1.2, MFJ2=1.3, MFJ1=1.4, MFJ0=1.2, RFJ2=1.3, RFJ1=1.4, RFJ0=1.2,
                    LFJ4=0.3, LFJ2=1.3, LFJ1=1.4, LFJ0=1.2, THJ4=0.6, THJ3=1.2, THJ2=0.15, THJ1=0.4, THJ0=-0.8),
    "wrap": _shape(FFJ2=1.0, FFJ1=1.2, FFJ0=0.9, MFJ2=1.0, MFJ1=1.2, MFJ0=0.9, RFJ2=1.0, RFJ1=1.2, RFJ0=0.9,
                   LFJ4=0.2, LFJ2=1.0, LFJ1=1.2, LFJ0=0.9, THJ4=0.4, THJ3=1.1, THJ2=0.1, THJ1=0.3, THJ0=-0.5),
    "hook": _shape(FFJ2=0.1, FFJ1=1.5, FFJ0=1.4, MFJ2=0.1, MFJ1=1.5, MFJ0=1.4, RFJ2=0.1, RFJ1=1.5, RFJ0=1.4,
                   LFJ2=0.1, LFJ1=1.5, LFJ0=1.4, THJ3=0.2),
    "pinch": _shape(FFJ2=0.9, FFJ1=0.6, FFJ0=0.3, MFJ2=0.2, RFJ2=0.2, LFJ2=0.2,
                    THJ4=0.9, THJ3=1.1, THJ2=0.1, THJ1=0.4, THJ0=-0.3),
}


def hand(shape="open", closure=1.0):
    """The finger targets of a shape at `closure` in [0, 1] (0 = open)."""
    c = float(np.clip(closure, 0.0, 1.0))
    return (1 - c) * SHAPES["open"] + c * SHAPES[shape]


class Controller:
    """Normalised actions that hold the palm at a pose and the fingers at joint angles."""

    STIFFNESS = 2.0   # arm and wrist targets are pushed past the goal by this multiple of the joint error

    def __init__(self, env):
        self.env = env
        self.model, self.data = env.handles()
        self.scratch = mujoco.MjData(self.model)
        self.site = self.model.site(PALM).id
        self.low, self.high = self.model.jnt_range[:NW, 0] + 0.01, self.model.jnt_range[:NW, 1] - 0.01
        self.position_only = False   # True: only the palm's position is reached, its orientation is free
        self.start()

    def start(self):
        self.joints = self.data.qpos[:NW].copy()
        self.fingers = SHAPES["open"].copy()

    def inverse_kinematics(self, T, iterations=60, rot_weight=0.3):
        """Arm and wrist joints that put the palm at T (damped least squares within the joint limits)."""
        m, s = self.model, self.scratch
        s.qpos[:] = self.data.qpos
        q = self.joints.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iterations):
            s.qpos[:NW] = q
            mujoco.mj_kinematics(m, s)
            mujoco.mj_comPos(m, s)
            ep = T[:3, 3] - s.site_xpos[self.site]
            er = mat_to_axisangle(T[:3, :3] @ s.site_xmat[self.site].reshape(3, 3).T)
            if np.linalg.norm(ep) < 1e-4 and (self.position_only or np.linalg.norm(er) < 1e-3):
                break
            mujoco.mj_jacSite(m, s, jp, jr, self.site)
            if self.position_only:
                J, e = jp[:, :NW], ep
            else:
                J, e = np.vstack([jp[:, :NW], rot_weight * jr[:, :NW]]), np.concatenate([ep, rot_weight * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(len(e)), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.low, self.high)
        return q

    def action(self, palm, fingers=None):
        if fingers is not None:
            self.fingers = np.asarray(fingers, float)
        self.joints = self.inverse_kinematics(palm)
        m, d = self.model, self.data
        arm = self.joints + self.STIFFNESS * (self.joints - d.qpos[:NW])
        gain, bias = m.actuator_gainprm[:N_ROBOT, 0], m.actuator_biasprm[:N_ROBOT, 1]
        ctrl = -bias * np.concatenate([arm, self.fingers]) / gain   # servo equilibrium: gain * ctrl + bias * q = load
        ctrl[:NW] += d.qfrc_bias[:NW] / gain[:NW]
        ctrl = np.clip(ctrl, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
        return np.clip((ctrl - self.env.gym.act_mean) / self.env.gym.act_rng, -1.0, 1.0)


# ---- scene state (world frame, read only)
# name -> (kind, body)
ENTITIES = {"door": ("articulation", "door"), "latch": ("articulation", "latch"), "handle": ("part", "latch"),
            "frame": ("fixture", "frame"), "table": ("fixture", "table"), "hand": ("robot", "forearm")}
FINGER_BODIES = {"thumb": "thdistal", "index": "ffdistal", "middle": "mfdistal", "ring": "rfdistal", "little": "lfdistal"}
PARTS = {"palm": "palm", **FINGER_BODIES}


def palm(env):
    return sim.site_pose(env, PALM)


def geoms(env, name) -> set:
    """Geom ids of an entity or hand part; the door without its latch, the frame without its door."""
    body = {**{k: b for k, (_, b) in ENTITIES.items()}, **PARTS}.get(name, name)
    inner = {"door": "latch", "frame": "door"}.get(name)
    return sim.body_geom_ids(env, body) - (sim.body_geom_ids(env, inner) if inner else set())


def scene(env) -> dict:
    m, d = env.handles()
    door, latch, frame, hand_pose = (sim.body_pose(env, "door"), sim.body_pose(env, "latch"),
                                     sim.body_pose(env, "frame"), palm(env))
    hinge, handle = float(d.joint("door_hinge").qpos[0]), d.site("S_handle").xpos.copy()
    on = {name: sim.touching(env, geoms(env, "hand"), geoms(env, name)) for name in ("latch", "door", "frame")}
    return {
        "palm": hand_pose,
        "fingertips": {k: d.site(v).xpos.copy() for k, v in TIPS.items()},
        "hand_qpos": d.qpos[:N_ROBOT].copy(),
        "door_frame": frame, "door_frame_pos": frame[:3, 3].copy(), "door": door,
        "door_hinge": hinge, "door_hinge_range": [0.0, 1.57], "door_open_angle": OPEN_ANGLE,
        "hinge_axis": door[:3, 2].copy(), "hinge_point": door[:3, :3] @ np.array([0.31, 0, 0]) + door[:3, 3],
        "latch": latch, "latch_angle": float(d.joint("latch").qpos[0]), "latch_range": [0.0, 1.8],
        "latch_axis": latch[:3, 1].copy(),
        "lever_center": latch[:3, :3] @ np.array([0.1, -0.15, 0]) + latch[:3, 3], "lever_axis": latch[:3, 0].copy(),
        "lever_half_length": 0.1, "lever_radius": 0.02,
        "handle": handle, "palm_to_handle": handle - hand_pose[:3, 3], "door_normal": -door[:3, 1],
        "hand_on_handle": on["latch"], "hand_on_door": on["door"], "hand_on_frame": on["frame"],
        "door_open": hinge >= OPEN_ANGLE, "success": env.success(),
    }
