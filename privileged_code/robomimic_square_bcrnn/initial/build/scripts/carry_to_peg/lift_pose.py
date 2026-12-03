"""Vertical lift that brings the held nut to an absolute carry height.

hand_goal.z = hand.z + (nut_target_z - nut.z): the hand rises by exactly what
the NUT still has to rise, read live, so the carry height is a statement about
the held object (its underside clear of the peg top), not about the wrist.
"""

import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    pose: dict
    rise_m: float
    nut_z: float


def run(ctx: NodeContext, nut_target_z: float, object_name: str = "SquareNut") -> Output:
    nut = ctx.tool("sim.get_object_pose", object_name=object_name)["pose"]["position"]
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    rise = float(nut_target_z) - float(nut["z"])
    pose = {
        "position": {
            "x": float(ee["position"]["x"]),
            "y": float(ee["position"]["y"]),
            "z": float(ee["position"]["z"]) + rise,
        },
        "rotation": dict(ee["rotation"]),
    }
    log.info("lift", extra={"data": {"nut_z": nut["z"], "rise": rise}})
    return {"pose": pose, "rise_m": rise, "nut_z": float(nut["z"])}
