"""Back the hand straight up off a grasp that failed, before it is tried again.

Recovery only: the jaws open, the hand rises along its own rotation by ``rise_m``
from wherever the failed leg left it. A rise that cannot finish is logged rather
than raised, since the retry re-plans from a fresh look either way.
"""

import logging
from typing import TypedDict

from gap import NodeContext

_log = logging.getLogger(__name__)


class Output(TypedDict):
    reached: dict


def run(ctx: NodeContext, rise_m: float = 0.08) -> Output:
    ctx.tool("robot.open_gripper", settle_steps=6)
    ee = ctx.tool("robot.get_ee_pose", arm_id=0)["pose"]
    p = ee["position"]
    target = {"position": {"x": p["x"], "y": p["y"], "z": p["z"] + float(rise_m)}, "rotation": dict(ee["rotation"])}
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=target)
    except Exception as exc:  # noqa: BLE001 - the retry re-plans from a fresh look either way
        _log.info("rise cut short", extra={"data": {"why": str(exc)[:300]}})
    reached = ctx.tool("robot.get_ee_pose", arm_id=0)["pose"]
    _log.info("backed off", extra={"data": {"from": p, "reached": reached["position"]}})
    return {"reached": reached}
