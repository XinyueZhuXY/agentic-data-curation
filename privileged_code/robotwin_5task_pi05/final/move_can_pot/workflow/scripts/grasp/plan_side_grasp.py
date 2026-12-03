"""Side grasp poses for an upright can, from its measured axis and height.

The hand comes in from the robot's side (+y), jaws horizontal, closing across
the can's diameter. Each candidate is one approach pitch (0 = horizontal,
positive = fingers tilted down): the pre-grasp end pose stands `standoff_m`
back along the approach, the grasp end pose puts the gripper centre (TCP,
0.12 m along the end pose's +x) on the can's axis at `grasp_frac` of its
height, and the lift pose raises that grasp by `lift_m`. The move node tries
the candidates in order.
"""

from __future__ import annotations

import math
from typing import TypedDict

from gap import NodeContext

TABLE_Z = 0.74
TCP_OFFSET = 0.12


class Output(TypedDict):
    candidates: list
    grasp_z: float


def _quat(pitch_deg: float, yaw_deg: float) -> dict:
    """Hand frame with +x along the approach: yaw about world z, then pitch down."""
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    # yaw (about z) then pitch about the rotated hand y axis (positive = +x down)
    qy = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    qp = (math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0)
    w1, x1, y1, z1 = qy
    w2, x2, y2, z2 = qp
    q = (w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
         w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2)
    return {"w": q[0], "x": q[1], "y": q[2], "z": q[3]}


def _ee(tcp: tuple, approach: tuple, back: float, rot: dict) -> dict:
    d = TCP_OFFSET + back
    return {"position": {"x": tcp[0] - d * approach[0], "y": tcp[1] - d * approach[1],
                         "z": tcp[2] - d * approach[2]}, "rotation": rot}


def run(ctx: NodeContext, can_center: dict, can_height_m: float, pitches_deg: list,
        grasp_frac: float = 0.5, standoff_m: float = 0.08, lift_m: float = 0.05,
        yaw_deg: float = 90.0) -> Output:
    grasp_z = TABLE_Z + max(0.03, grasp_frac * can_height_m)
    tcp = (float(can_center["x"]), float(can_center["y"]), grasp_z)
    cands = []
    for p in pitches_deg:
        a, y = math.radians(p), math.radians(yaw_deg)
        approach = (math.cos(a) * math.cos(y), math.cos(a) * math.sin(y), -math.sin(a))
        rot = _quat(p, yaw_deg)
        cands.append({
            "pitch_deg": p,
            "pre": _ee(tcp, approach, standoff_m, rot),
            "grasp": _ee(tcp, approach, 0.0, rot),
            "lift": _ee((tcp[0], tcp[1], tcp[2] + lift_m), approach, 0.0, rot),
        })
    return {"candidates": cands, "grasp_z": grasp_z}
