"""Grasp pose on the moka pot's lid knob, straight above the pot's axis.

Held by the knob, the pot hangs with its centre of mass under the jaws, so
nothing twists it about the jaw axis while it is lifted and carried (held by its
handle it sags and swings by up to tens of degrees). The knob is the pot's
highest point and was located from depth by the survey (``pot_center`` xy and
``pot_top_z``). The jaws close along world x across the ~1 cm knob; the grip
point sits ``grip_below_top`` under the knob's top, which keeps the fingertips
(~11 mm under the grip point on this hand) just above the lid around the knob.
"""

from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    grasp_pose: dict
    knob_obb: dict
    grip_offset: dict


def _q(r):
    return [r["x"], r["y"], r["z"], r["w"]]


def top_down(heading_rad: float, current_rot: dict) -> dict:
    best = None
    for h in (heading_rad, heading_rad + np.pi):
        x = np.array([np.cos(h), np.sin(h), 0.0])
        z = np.array([0.0, 0.0, -1.0])
        r = Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z]))
        d = (r * Rotation.from_quat(_q(current_rot)).inv()).magnitude()
        if best is None or d < best[0]:
            best = (d, r)
    qx, qy, qz, qw = best[1].as_quat()
    return {"x": float(qx), "y": float(qy), "z": float(qz), "w": float(qw)}


def run(ctx: NodeContext, pot_center: dict, pot_top_z: float, close_heading_deg: float = 0.0,
        grip_below_top: float = 0.009, tcp_drop: float = 0.107) -> Output:
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    rot = top_down(np.radians(close_heading_deg), cur["rotation"])
    table_z = float(pot_center["z"])
    mid_z = table_z + 0.5 * (float(pot_top_z) - table_z)
    gx, gy = float(pot_center["x"]), float(pot_center["y"])
    gz = float(pot_top_z) - grip_below_top
    grasp = {"position": {"x": gx, "y": gy, "z": gz + tcp_drop}, "rotation": rot}
    knob_obb = {"center": {"x": gx, "y": gy, "z": float(pot_top_z) - 0.01}, "extent": {"x": 0.006, "y": 0.006, "z": 0.01},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}
    offset = {"x": 0.0, "y": 0.0, "z": gz + tcp_drop - mid_z}
    return {"grasp_pose": grasp, "knob_obb": knob_obb, "grip_offset": offset}
