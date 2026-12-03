"""Poses for gripping the stove knob lever at its pivot.

The jaws close across the lever (the lever's heading comes from the survey), so
the closing axis is the lever heading + 90 deg. The hand's closing axis is its
tool-frame x (the fingers of this hand sit along the tool x axis of the pose
``robot.get_ee_pose`` reports), so the top-down rotation is built with tool x
on the closing direction and tool z straight down; of the two jaw-symmetric
choices the one nearer the current wrist yaw is kept. The grip height puts the
pads ``grip_below_top`` under the lever's measured top, above the knob's base
disc.
"""

from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    hover_pose: dict
    grip_pose: dict
    retreat_pose: dict
    close_heading_deg: float


def _q(r):
    return [r["x"], r["y"], r["z"], r["w"]]


def top_down(heading_rad: float, current_rot: dict) -> dict:
    best = None
    for h in (heading_rad, heading_rad + np.pi):
        x = np.array([np.cos(h), np.sin(h), 0.0])
        z = np.array([0.0, 0.0, -1.0])
        y = np.cross(z, x)
        r = Rotation.from_matrix(np.column_stack([x, y, z]))
        d = (r * Rotation.from_quat(_q(current_rot)).inv()).magnitude()
        if best is None or d < best[0]:
            best = (d, r)
    qx, qy, qz, qw = best[1].as_quat()
    return {"x": float(qx), "y": float(qy), "z": float(qz), "w": float(qw)}


def run(ctx: NodeContext, knob_center: dict, knob_top_z: float, lever_yaw_deg: float = 0.0,
        grip_below_top: float = 0.015, tcp_drop: float = 0.107, hover: float = 0.07,
        retreat: float = 0.08) -> Output:
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    heading = np.radians(lever_yaw_deg) + 0.5 * np.pi
    rot = top_down(heading, cur["rotation"])
    kx, ky = float(knob_center["x"]), float(knob_center["y"])
    z = float(knob_top_z) - grip_below_top + tcp_drop
    pose = lambda zz: {"position": {"x": kx, "y": ky, "z": zz}, "rotation": rot}
    return {"hover_pose": pose(z + hover), "grip_pose": pose(z), "retreat_pose": pose(z + retreat),
            "close_heading_deg": float(np.degrees(heading))}
