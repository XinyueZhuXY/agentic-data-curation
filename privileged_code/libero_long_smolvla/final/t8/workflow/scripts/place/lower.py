"""Lower the held pot straight down until its base is just above the burner plate.

At the grasp the pot stood on the table, so the hand must end the descent the
plate's height above the grasp height, plus a small drop clearance.
"""

import logging
from typing import Any, TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    place_position: dict[str, float]


def run(ctx: NodeContext, slot: dict[str, float], ee_pose_at_grasp: dict[str, Any], table_z: float,
        drop_clearance_m: float = 0.006) -> Output:
    here = ctx.tool("robot.get_ee_pose")["pose"]
    z = float(ee_pose_at_grasp["position"]["z"]) + float(slot["z"]) - float(table_z) + drop_clearance_m
    pose = {"position": {"x": float(here["position"]["x"]), "y": float(here["position"]["y"]), "z": z},
            "rotation": here["rotation"]}
    ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    a = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    log.info("lower", extra={"data": {"dz_m": a["z"] - z, "target_z": z}})
    return {"place_position": pose["position"]}
