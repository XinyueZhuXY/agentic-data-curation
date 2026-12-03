"""Lift the held object straight up by ``lift_m`` at the grasp rotation."""

import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    lifted: dict
    gripper: float


def run(ctx: NodeContext, lift_m: float = 0.06) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    p = dict(ee["position"])
    p["z"] = float(p["z"]) + lift_m
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose={"position": p, "rotation": ee["rotation"]})
    except Exception as exc:  # noqa: BLE001
        log.info("lift stalled", extra={"data": {"error": str(exc)[:300]}})
    got = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    g = ctx.tool("robot.get_gripper")
    log.info("lift", extra={"data": {"dz": round(float(got["z"]) - float(ee["position"]["z"]), 4), "gripper": g}})
    return {"lifted": got, "gripper": float(g.get("fraction", g.get("position", -1.0))) if isinstance(g, dict) else float(g)}
