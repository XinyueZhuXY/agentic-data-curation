"""Hover and grasp poses for a top-down pinch of the standing pod.

Adapted from grasping-direct-ik's compute_align_pose: the hand pre-rotates at
a hover straight above the grasp and then descends along z only. Poses are
stated for the hand frame that ``robot.go_to_pose`` servoes (its origin sits
``hand_above_grip`` above the pads' centre along the approach axis). The pod
is a cylinder, so the jaw heading is free; the hand is turned to ``hand_yaw``
(about world z, from the arm's start orientation) - the heading it needs later
over the holder - so nothing has to turn while the pod is held.

The pads close ``grip_below_top`` under the pod's top face - high on the pod,
so that later the fingertips stay above the holder's rim while the pod's
lower part is already inside the cup.
"""

from typing import TypedDict

import numpy as np
from gap import NodeContext


def down_rotation(hand_yaw: float) -> dict:
    """Hand pointing straight down, turned ``hand_yaw`` about world z from the start heading."""
    a = 0.7071068
    c, s = np.cos(0.5 * hand_yaw), np.sin(0.5 * hand_yaw)
    return {"w": 0.0, "x": float(-a * (c + s)), "y": float(a * (c - s)), "z": 0.0}


class Output(TypedDict):
    align_pose: dict
    grasp_pose: dict


def run(
    ctx: NodeContext,
    pod_top: dict,
    hand_yaw: float = 0.0,
    grip_below_top: float = 0.010,
    hand_above_grip: float = 0.107,
    clearance: float = 0.06,
) -> Output:
    x, y, top = float(pod_top["x"]), float(pod_top["y"]), float(pod_top["z"])
    hand_z = top - grip_below_top + hand_above_grip
    rot = down_rotation(float(hand_yaw))
    grasp = {"position": {"x": x, "y": y, "z": hand_z}, "rotation": dict(rot)}
    align = {"position": {"x": x, "y": y, "z": hand_z + clearance}, "rotation": dict(rot)}
    return {"align_pose": align, "grasp_pose": grasp}
