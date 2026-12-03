"""Open hand backs straight up by `dz` (keeps the current rotation)."""
import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    z: float


def run(ctx: NodeContext, dz: float) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    p = ee["position"]
    try:
        ctx.tool("robot.go_to_pose", pose={"position": {"x": p["x"], "y": p["y"], "z": float(p["z"]) + dz},
                                           "rotation": ee["rotation"]}, tolerance=0.008, max_steps=10)
    except Exception as exc:  # noqa: BLE001
        logger.warning("stall", extra={"data": {"msg": str(exc)[:400]}})
    return {"z": float(ctx.tool("robot.get_ee_pose")["pose"]["position"]["z"])}
