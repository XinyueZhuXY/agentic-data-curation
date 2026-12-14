"""Hand shapes, motion and scene state of the RoboCasa GR-1 tabletop tasks, used by the GaP connector (gap_connector.py).

The robot moves as in the DexMimicGen GR-1 task (benchmarks/dexmimicgen/skills.py), with its targets in the robot's base
frame and RoboCasa's hand commands. Arms: 0 = right, 1 = left."""
from __future__ import annotations

import numpy as np

from benchmarks.dexmimicgen import skills as dexmimicgen
from benchmarks.dexmimicgen.skills import LEFT, RIGHT, SIDES
from benchmarks.gap_common import sim_state as sim


class GR1Fourier(dexmimicgen.GR1Fourier):
    """GR-1 with Fourier hands. The hands clip their commands to the joint ranges [0, JOINT_MAX]: values <= 0 are open."""

    MOTION = ("absolute targets in the robot's base frame for the whole-body inverse kinematics over arms and waist, "
              "rate-limited target moves")
    JOINT_MAX = np.array([1.57, 1.57, 1.57, 1.57, 1.22, 1.74])
    SHAPES = {
        "open": [-1.5, -1.5, -1.5, -1.5, -3.0, 3.0],
        "closed": [1.5, 1.5, 1.5, 1.5, 3.0, 3.0],
        "power": [1.5, 1.5, 1.5, 1.5, 3.0, 3.0],       # = closed
        "wrap": [1.5, 1.5, 1.5, 1.4, 0.7, 3.0],        # fingers wrapped, thumb half bent
        "pinch": [-1.5, -1.5, -1.5, 1.2, 0.8, 3.0],    # index and thumb
        "hook": [1.2, 1.2, 1.2, 1.2, -3.0, 3.0],       # four fingers bent, thumb straight
        "point": [1.5, 1.5, 1.5, -1.5, 3.0, 3.0],      # index straight, the rest closed
    }

    def start(self):
        super().start()
        self.home = [g.copy() for g in self.goal]

    def shape(self, name="open", closure=1.0):
        """A named shape; closure < 1 interpolates the joint targets from open to the shape, with its thumb rotation."""
        h = np.array(self.SHAPES[name], float)
        if name == "open" or closure >= 1.0:
            return h
        opened, closed = np.clip(self.SHAPES["open"], 0.0, self.JOINT_MAX), np.clip(h, 0.0, self.JOINT_MAX)
        h = opened + max(0.0, float(closure)) * (closed - opened)
        h[5] = closed[5]
        return h

    def joints(self, arm):
        """The hand's 11 measured joint angles."""
        e = self.env.env
        return e.sim.data.qpos[e.robots[0]._ref_gripper_joint_pos_indexes[SIDES[arm]]].copy()

    def to_input_frame(self, T):
        return np.linalg.inv(sim.body_pose(self.env, "robot0_base")) @ T


# ---- scene state (world frame, read only)
def entities(env) -> dict:
    """name -> (kind, body) of the task's objects, fixtures and articulated parts"""
    e = env.env
    ent = {"obj": ("object", e.objects["obj"].root_body), "microwave": ("fixture", e.microwave.root_body),
           "microwave_door": ("articulation", e.microwave.door_name)}
    ent.update({n: ("object", o.root_body) for n, o in e.objects.items() if n.startswith("distractor")})
    return ent


def _object(env) -> dict:
    """Pose, box and model of the object to move."""
    from robosuite.utils.mjcf_utils import string_to_array
    e = env.env
    o, T = e.objects["obj"], sim.body_pose(env, e.objects["obj"].root_body)
    bottom, top = np.asarray(o.bottom_offset, float), np.asarray(o.top_offset, float)
    side = o.worldbody.find(f"./body/site[@name='{o.naming_prefix}horizontal_radius_site']")
    half = np.append(np.abs(string_to_array(side.get("pos"))[:2]), (top[2] - bottom[2]) / 2)
    z = [(T[:3, :3] @ p + T[:3, 3])[2] for p in o.get_bbox_points()]
    info = next(c.get("info", {}) for c in e.get_ep_meta()["object_cfgs"] if c["name"] == "obj")
    return dict(obj=T, obj_center=T[:3, :3] @ ((bottom + top) / 2) + T[:3, 3], obj_bottom_z=float(min(z)),
                obj_top_z=float(max(z)), obj_half=half, obj_radius=float(o.horizontal_radius), obj_cat=info["cat"],
                obj_inst="/".join(info["mjcf_path"].split("/")[-3:-1]))


def microwave(env) -> dict:
    """door: 0 closed .. 1 open (closed: at most 0.005). q: hinge angle (rad, 0 closed); turning by +angle about hinge_axis
    closes the door. close_dir: the direction in which the handle moves when the door closes. int: corners p0, px, py, pz
    of the interior."""
    from robocasa.utils.object_utils import obj_inside_of
    e = env.env
    mw, (m, d) = e.microwave, sim.handles(env)
    joint = d.joint(f"{mw.name}_microjoint")
    hinge, axis = joint.xanchor.copy(), joint.xaxis.copy()
    handle = (d.geom(mw.handle_name) if mw.handle_name in {m.geom(i).name for i in range(m.ngeom)}
              else d.body(mw.handle_name)).xpos.copy()
    close_dir = np.cross(axis, handle - hinge)
    p0, px, py, pz = mw.get_int_sites(relative=False)
    door = float(mw.get_door_state(env=e)["door"])
    return dict(door=door, q=float(joint.qpos[0]), hinge_pos=hinge, hinge_axis=axis, handle=handle,
                close_dir=close_dir / np.linalg.norm(close_dir), door_pose=sim.body_pose(env, mw.door_name),
                int=[p0, px, py, pz], int_center=p0 + ((px - p0) + (py - p0) + (pz - p0)) / 2,
                obj_inside=bool(obj_inside_of(e, "obj", mw, partial_check=True)), door_closed=door <= 0.005)


def scene(env, robot) -> dict:
    from robocasa.utils.object_utils import check_obj_fixture_contact
    e = env.env
    eef = [robot.hand_pose(a) for a in (RIGHT, LEFT)]
    joints = [robot.joints(a) for a in (RIGHT, LEFT)]
    hands = [sim.body_geom_ids(env, robot.gripper(a).root_body) for a in (RIGHT, LEFT)]

    def touched(name):
        geoms = sim.body_geom_ids(env, entities(env)[name][1])
        return [sim.touching(env, h, geoms) for h in hands]
    on_table, on_obj = bool(check_obj_fixture_contact(e, "obj", e.counter)), touched("obj")
    return dict(**_object(env), eef=eef, eef_base=[robot.to_input_frame(T) for T in eef], hand_q=joints,
                hand_closed=[bool(np.mean(q[3:]) > 0.6) for q in joints], hand_obj=on_obj, obj_on_table=on_table,
                holding=[t and not on_table for t in on_obj], mw=microwave(env), hand_door=touched("microwave_door"),
                success=env.success())
