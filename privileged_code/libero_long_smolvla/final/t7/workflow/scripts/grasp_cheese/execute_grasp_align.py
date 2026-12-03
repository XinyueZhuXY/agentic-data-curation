"""Straight Cartesian leg to a pose, tolerant of a stall on contact.

``robot.go_to_pose_cartesian`` raises when the servo stalls short of the goal.
On a descend onto an object that is the fingertips touching it or the table,
which is where the jaws should close anyway, so a stall within
``stall_ok_m`` of the goal is accepted and reported; anything further raises
with the measured gap.
"""

import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    reached: dict
    error_m: float
    stalled: bool


def run(ctx: NodeContext, pose: dict, stall_ok_m: float = 0.03) -> Output:
    stalled = False
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    except Exception as exc:  # noqa: BLE001
        stalled = True
        logger.info("cartesian leg stalled", extra={"data": {"error": str(exc)[:300]}})
    reached = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    p = pose["position"]
    err = math.sqrt(sum((float(reached[k]) - float(p[k])) ** 2 for k in ("x", "y", "z")))
    if err > stall_ok_m:
        raise RuntimeError(f"cartesian leg stopped {err:.3f} m from goal: requested "
                           f"({p['x']:.3f}, {p['y']:.3f}, {p['z']:.3f}), reached "
                           f"({reached['x']:.3f}, {reached['y']:.3f}, {reached['z']:.3f})")
    return {"reached": dict(reached), "error_m": float(err), "stalled": stalled}
