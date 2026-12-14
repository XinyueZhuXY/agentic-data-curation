"""Hand shapes, motion and scene state of the DexMimicGen tasks, used by the GaP connector (gap_connector.py).

Arms: RIGHT = 0, LEFT = 1. Poses are world-frame grip-site poses (4x4). Hand commands are six joint targets in radians,
[pinky, ring, middle, index, thumb_bend, thumb_rotation]."""
from __future__ import annotations

import numpy as np

from benchmarks.gap_common import sim_state as sim
from benchmarks.gap_common.geometry import mat_to_axisangle, step_toward, tilt_deg, translate

RIGHT, LEFT = 0, 1
SIDES = ("right", "left")
JOINTS = ["pinky", "ring", "middle", "index", "thumb_bend", "thumb_rotation"]


# ---- robots: hand shapes and motion
class Robot:
    """One robot of these tasks. `action(goals, hands)` gives the control step's action toward the goal poses {arm: pose}
    with the hand commands {arm: six numbers}; arms left out keep their goal and command."""

    SHAPES: dict = {}
    CLOSING = 4   # the first numbers of a shape that `closure` scales

    def __init__(self, env):
        self.env = env

    def start(self):
        """Hold the pose the robot has now, with open hands."""
        self.goal = [self.hand_pose(RIGHT), self.hand_pose(LEFT)]
        self.hands = [self.shape("open"), self.shape("open")]

    def shape(self, name="open", closure=1.0):
        h = np.array(self.SHAPES[name], float)
        h[: self.CLOSING] *= float(np.clip(closure, 0.0, 1.0))
        return h

    def gripper(self, arm):
        raise NotImplementedError

    def hand_pose(self, arm):
        raise NotImplementedError

    def action(self, goals=None, hands=None):
        for a, g in (goals or {}).items():
            self.goal[a] = np.asarray(g, float)
        for a, h in (hands or {}).items():
            self.hands[a] = np.asarray(h, float)
        return self.command()


class PandaInspire(Robot):
    """Two Panda arms with Inspire hands: operational-space deltas, closed loop on the measured grip site."""

    POS_SCALE, ROT_SCALE = 0.05, 0.5   # an action of 1 = 5 cm / 0.5 rad per step
    CLOSING = 5
    MOTION = "OSC_POSE delta, closed loop on the measured grip site"
    SHAPES = {
        "open": [0.0, 0.0, 0.0, 0.0, 0.0, 1.57],
        "power": [1.5, 1.5, 1.5, 1.5, 0.0, 1.57],      # four fingers closed (a handle)
        "wrap": [1.48, 1.55, 1.44, 1.0, 0.42, 1.57],   # fingers around a round body, thumb bent
        "pinch": [0.0, 0.0, 0.0, 1.2, 0.6, 1.57],      # index and thumb
        "hook": [1.2, 1.2, 1.2, 1.2, 0.0, 1.57],       # fingers bent, thumb out
    }

    def gripper(self, arm):
        return self.env.env.robots[arm].gripper["right"]

    def hand_pose(self, arm):
        return sim.site_pose(self.env, self.env.env.robots[arm].eef_site_id["right"])

    def command(self):
        return np.concatenate([x for a in (RIGHT, LEFT) for x in (self._delta(a), self.hands[a])])

    def _delta(self, arm):
        cur, goal = self.hand_pose(arm), self.goal[arm]
        B = sim.body_pose(self.env, self.env.env.robots[arm].robot_model.root_body)[:3, :3]

        def scaled(v, limit):
            n = np.linalg.norm(v)
            return (v * (limit / n) if n > limit else v) / limit
        return np.concatenate([scaled(B.T @ (goal[:3, 3] - cur[:3, 3]), self.POS_SCALE),
                               scaled(B.T @ mat_to_axisangle(goal[:3, :3] @ cur[:3, :3].T), self.ROT_SCALE)])


class GR1Fourier(Robot):
    """GR-1 humanoid with Fourier hands: absolute targets for the whole-body inverse kinematics. The commanded target
    moves toward the goal by at most MAX_POS and MAX_ROT per step."""

    MAX_POS, MAX_ROT = 0.012, 0.08
    MOTION = "absolute targets for the whole-body inverse kinematics, rate-limited target moves"
    SHAPES = {
        "open": [0.0, 0.0, 0.0, 0.0, 0.3, 1.57],
        "wrap": [1.5, 1.5, 1.5, 1.4, 0.7, 1.57],       # around a cup, can or bowl
        "power": [1.6, 1.6, 1.6, 1.5, 0.4, 1.57],
        "pinch": [0.0, 0.0, 0.0, 1.2, 0.8, 1.57],
        "hook": [1.2, 1.2, 1.2, 1.2, 0.3, 1.57],
    }

    def start(self):
        super().start()
        self.target = [g.copy() for g in self.goal]

    def gripper(self, arm):
        return self.env.env.robots[0].gripper[SIDES[arm]]

    def hand_pose(self, arm):
        return sim.site_pose(self.env, self.env.env.robots[0].eef_site_id[SIDES[arm]])

    def to_input_frame(self, T):
        """A world pose in the frame the controller takes its targets in (here the world)."""
        return T

    def command(self):
        self.target = [step_toward(t, g, self.MAX_POS, self.MAX_ROT) for t, g in zip(self.target, self.goal)]
        T = [self.to_input_frame(t) for t in self.target]
        return np.concatenate([x for t in T for x in (t[:3, 3], mat_to_axisangle(t[:3, :3]))] + self.hands)


ROBOTS = {"drawer_cleanup": PandaInspire, "pouring": GR1Fourier}


# ---- scene state (world frame, read only)
def entities(env) -> dict:
    """name -> (kind, body) of the task's objects, fixtures and articulated parts"""
    e = env.env
    if env.task == "drawer_cleanup":
        return {"mug": ("object", e.cleanup_object.root_body), "drawer": ("articulation", "DrawerObject_drawer_link"),
                "cabinet": ("fixture", e.drawer.root_body), "table": ("fixture", "table")}
    return {"cup": ("object", e.cup.root_body), "ball": ("object", e.ball.root_body),
            "bowl": ("object", e.bowl.root_body), "pad": ("fixture", e.pad.root_body), "table": ("fixture", "table")}


def scene(env, robot) -> dict:
    return {"drawer_cleanup": _drawer_cleanup, "pouring": _pouring}[env.task](env, robot)


def _touched(env, robot, name):
    """[right, left]: does the hand touch the entity"""
    geoms = sim.body_geom_ids(env, entities(env)[name][1])
    return [sim.touching(env, sim.body_geom_ids(env, robot.gripper(a).root_body), geoms) for a in (RIGHT, LEFT)]


def _drawer_cleanup(env, robot) -> dict:
    e = env.env
    mug, link, cabinet = (sim.body_pose(env, entities(env)[k][1]) for k in ("mug", "drawer", "cabinet"))
    return dict(
        eef=[robot.hand_pose(RIGHT), robot.hand_pose(LEFT)],
        drawer_q=float(e.sim.data.qpos[e.drawer_qpos_addr]),   # slide joint (m): 0 closed, < 0 open
        drawer_q_open=-0.2,
        drawer_link=link, drawer_cabinet=cabinet,
        handle_center=translate(link, link[:3, :3] @ np.array([0.0, -0.22, 0.03]))[:3, 3],
        handle_axis=link[:3, 0].copy(), handle_half_length=0.117,
        pull_dir=-link[:3, 1].copy(),                          # the direction that opens the drawer
        drawer_inside=translate(link, link[:3, :3] @ np.array([0.0, 0.0, -0.08]))[:3, 3],   # centre of its floor
        drawer_inner_half=[0.17, 0.15],
        mug=mug, mug_upright_deg=tilt_deg(mug),
        mug_in_drawer=bool(e._check_object()), mug_lifted=bool(mug[2, 3] > e.table_offset[2] + 0.1),
        drawer_closed=bool(e._check_drawer_close()),
        hand_on_drawer=_touched(env, robot, "drawer"), hand_on_mug=_touched(env, robot, "mug"),
        success=env.success())


def _pouring(env, robot) -> dict:
    e = env.env
    cup, ball, bowl, pad = (sim.body_pose(env, entities(env)[k][1]) for k in ("cup", "ball", "bowl", "pad"))
    rel = ball[:3, 3] - cup[:3, 3]
    along = float(rel @ cup[:3, 2])                            # the ball in the cup frame: along its axis, off its axis
    radial = float(np.linalg.norm(rel - along * cup[:3, 2]))
    ball_xy = float(np.linalg.norm(ball[:2, 3] - bowl[:2, 3]))
    on_cup, on_bowl = _touched(env, robot, "cup"), _touched(env, robot, "bowl")
    return dict(
        eef=[robot.hand_pose(RIGHT), robot.hand_pose(LEFT)], cup=cup, ball=ball, bowl=bowl, pad=pad,
        cup_tilt_deg=tilt_deg(cup), bowl_tilt_deg=tilt_deg(bowl),
        ball_in_cup=bool(radial < 0.04 and -0.12 < along < 0.01), ball_cup_along=along, ball_cup_radial=radial,
        ball_in_bowl=bool(e.check_contact(e.bowl, e.ball) and ball_xy < 0.1), ball_xy_to_bowl=ball_xy,
        bowl_on_pad=bool(e.check_contact(e.pad, e.bowl)),
        bowl_xy_to_pad=float(np.linalg.norm(bowl[:2, 3] - pad[:2, 3])),
        bowl_upright=bool(1.0 - bowl[2, 2] < 0.05),
        holding=[{"cup": c, "bowl": b} for c, b in zip(on_cup, on_bowl)],
        success=env.success())
