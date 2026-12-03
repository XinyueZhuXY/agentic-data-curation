"""Waypoints that close the machine's hinged lid by pushing it over.

The lid is hinged at the holder's back edge (holder frame -y) and starts
fully open, leaning back over the machine body at about 60 deg from
horizontal. Its back (outer) face looks toward -y, so it is closed by
pushing toward +y from behind: come over the lid's top, drop in behind it
above the machine body, sweep toward +y until the lid is past vertical, then
press it down flat over the holder.

The holder frame is the one the scene cameras measured: origin on the
holder's axis, z up, +y pointing away from the lid (``machine_yaw``).
Waypoints are given for the pads' centre in that frame (metres; heights
above the measured rim) and returned as hand poses in the robot base frame.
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
    over_pose: dict
    behind_pose: dict
    sweep_pose: dict
    front_pose: dict
    press_pose: dict
    clear_pose: dict


def run(
    ctx: NodeContext,
    holder_center: dict,
    rim_z: float,
    machine_yaw: float,
    hand_yaw: float = 0.0,
    behind_y: float = -0.14,
    over_z: float = 0.13,
    push_z: float = 0.085,
    sweep_end_y: float = -0.005,
    front_y: float = 0.025,
    press_z: float = 0.030,
    clear_z: float = 0.11,
    hand_above_grip: float = 0.107,
) -> Output:
    c = np.array([float(holder_center["x"]), float(holder_center["y"])])
    cy, sy = np.cos(float(machine_yaw)), np.sin(float(machine_yaw))
    rot = np.array([[cy, -sy], [sy, cy]])

    def pose(hy: float, hz: float) -> dict:
        xy = c + rot @ np.array([0.0, hy])
        return {"position": {"x": float(xy[0]), "y": float(xy[1]),
                             "z": float(rim_z) + hz + hand_above_grip}, "rotation": down_rotation(float(hand_yaw))}

    return {
        "over_pose": pose(behind_y, over_z),
        "behind_pose": pose(behind_y, push_z),
        "sweep_pose": pose(sweep_end_y, push_z),
        "front_pose": pose(front_y, push_z),
        "press_pose": pose(front_y, press_z),
        "clear_pose": pose(front_y, clear_z),
    }
