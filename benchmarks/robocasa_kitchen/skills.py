"""Motion and scene state of the RoboCasa kitchen tasks, used by the GaP connector (gap_connector.py). Poses are world-frame
poses of the gripper's grip site (4x4)."""
from __future__ import annotations

import numpy as np

from benchmarks.gap_common import sim_state as sim
from benchmarks.gap_common.geometry import mat_to_axisangle, pose


class PandaOmron:
    """The robot's 12-number actions: the arm follows a world-frame goal, closed loop on the measured grip site, or the base
    moves and carries the arm."""

    POS_SCALE, ROT_SCALE = 0.05, 0.5   # an arm action of 1 = 5 cm / 0.5 rad per step
    OPEN, CLOSE = -1.0, 1.0

    def __init__(self, env):
        self.env = env

    def start(self):
        self.goal = self.hand_pose()
        self.grip = self.OPEN

    @property
    def gripper(self):
        return self.env.env.robots[0].gripper["right"]

    def hand_pose(self):
        return sim.site_pose(self.env, self.env.env.robots[0].eef_site_id["right"])

    def arm_frame(self):
        """The frame the arm's deltas are expressed in; it turns with the base."""
        return sim.site_pose(self.env, "robot0_right_center")

    def base_pose(self):
        """Position of the mobile base; x axis = the direction the robot faces."""
        return pose(sim.body_pose(self.env, "mobilebase0_base")[:3, 3], self.arm_frame()[:3, :3])

    def base_joints(self) -> dict:
        """Positions of the base's and the torso's joints: forward (m), side (m), yaw (rad), torso (m)."""
        m, d = sim.handles(self.env)
        names = [m.joint(i).name for i in range(m.njnt)]
        return {n: float(d.joint(n).qpos[0]) for n in names if n.startswith("mobilebase0_") or "torso" in n}

    def gripper_joints(self):
        return np.array([self.env.env.sim.data.get_joint_qpos(j) for j in self.gripper.joints])

    def gripper_width(self) -> float:
        return float(np.abs(self.gripper_joints()).sum())

    def geoms(self, part="gripper") -> set:
        """Geom ids of the gripper or of the whole robot."""
        if part == "gripper":
            return sim.body_geom_ids(self.env, self.gripper.root_body)
        m, _ = sim.handles(self.env)
        return {g for g in range(m.ngeom)
                if m.body(m.geom_bodyid[g]).name.startswith(("robot0_", "gripper0_", "mobilebase0_"))}

    def grasped(self) -> bool:
        """Both finger pads touch the object to move."""
        m, _ = sim.handles(self.env)
        obj = sim.body_geom_ids(self.env, self.env.env.objects["obj"].root_body)
        return all(sim.touching(self.env, {m.geom(n).id for n in self.gripper.important_geoms[f"{side}_fingerpad"]}, obj)
                   for side in ("left", "right"))

    def action(self, goal=None, grip=None, speed=1.0):
        """Toward the goal pose at up to `speed` times the arm's largest step; arguments left out keep their value."""
        self.goal = self.goal if goal is None else goal
        self.grip = self.grip if grip is None else float(grip)
        cur, R = self.hand_pose(), self.arm_frame()[:3, :3].T

        def limited(v):
            n = np.linalg.norm(v)
            return v * (speed / n) if n > speed else v
        a = np.zeros(12)
        a[0:3] = limited(R @ (self.goal[:3, 3] - cur[:3, 3]) / self.POS_SCALE)
        a[3:6] = limited(R @ mat_to_axisangle(self.goal[:3, :3] @ cur[:3, :3].T) / self.ROT_SCALE)
        a[6], a[11] = self.grip, -1.0
        return a

    def base_action(self, velocity):
        """Base velocities [forward, left, counter-clockwise] in [-1, 1]."""
        return np.concatenate([np.zeros(6), [self.grip], velocity, [0.0, 1.0]])


# ---- scene state (world frame, read only)
def entities(env) -> dict:
    """name -> (kind, body) of the task's objects and fixtures"""
    e = env.env
    return {**{n: ("object", o.root_body) for n, o in e.objects.items()},
            "sink": ("fixture", e.sink.root_body), "counter": ("fixture", e.counter.root_body)}


def world_box(env, body):
    """World axis-aligned box (low, high) of a body's collision geometry."""
    pts = sim.collision_points(env, body)
    return pts.min(0), pts.max(0)


def _box(sites):
    """(centre, axes, half extents) of a fixture's box from its corner sites p0, px, py, pz."""
    p0, *corners = [np.asarray(s, float) for s in sites]
    edges = [c - p0 for c in corners]
    half = np.array([np.linalg.norm(v) / 2 for v in edges])
    return p0 + sum(edges) / 2, np.stack([v / np.linalg.norm(v) for v in edges], 1), half


def scene(env, robot) -> dict:
    from robocasa.utils.object_utils import gripper_obj_far, obj_inside_of
    e = env.env
    body = e.objects["obj"].root_body
    low, high = world_box(env, body)
    info = next(c["info"] for c in e.object_cfgs if c["name"] == "obj")
    sink, axes, sink_half = _box(e.sink.get_int_sites(relative=False))
    counter, _, counter_half = _box(e.counter.get_ext_sites(relative=False))
    top = float(counter[2] + counter_half[2])
    return dict(
        eef=robot.hand_pose(), arm_frame=robot.arm_frame(), base=robot.base_pose(), base_joints=robot.base_joints(),
        gripper_qpos=robot.gripper_joints(), gripper_width_m=robot.gripper_width(),
        obj=sim.body_pose(env, body), obj_aabb_lo=low, obj_aabb_hi=high, obj_category=info["cat"],
        obj_instance=info["mjcf_path"].split("/objects/")[-1], grasped=robot.grasped(), obj_lifted_m=float(low[2] - top),
        sink_center=sink, sink_R=axes, sink_half=sink_half, sink_top_z=float(sink[2] + sink_half[2]),
        counter_top_z=top, counter_center=counter, counter_half=counter_half,
        distractors={n: sim.body_pose(env, o.root_body) for n, o in e.objects.items() if n != "obj"},
        obj_in_sink=bool(obj_inside_of(e, "obj", e.sink, partial_check=True)), gripper_obj_far=bool(gripper_obj_far(e)),
        success=env.success())
