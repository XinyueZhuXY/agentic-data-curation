"""Move the hand to a pose and report where it came to rest.

``robot.go_to_pose`` raises when the servo stalls; a stall within
``accept_m`` of the target (contact, a held object pulling) is accepted and
reported, a larger miss raises with the measured error.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    reached: dict
    error_m: float
    stalled: bool


def run(ctx: NodeContext, pose: dict, accept_m: float = 0.01, cartesian: bool = False, max_steps: int = 0) -> Output:
    stalled = False
    try:
        if cartesian:
            ctx.tool("robot.go_to_pose_cartesian", pose=pose)
        else:
            ctx.tool("robot.go_to_pose", pose=pose, max_steps=int(max_steps))
    except Exception as exc:  # noqa: BLE001 - a stall is judged by the measured error below
        stalled = True
        log.info("move stalled", extra={"data": {"error": str(exc)[:300]}})
    got = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    p = pose["position"]
    err = float(np.linalg.norm([got["x"] - p["x"], got["y"] - p["y"], got["z"] - p["z"]]))
    log.info("move", extra={"data": {"err_m": round(err, 4), "stalled": stalled}})
    if err > accept_m:
        raise RuntimeError(f"hand stopped {err * 1000:.1f} mm from the target (accept {accept_m * 1000:.0f} mm)")
    return {"reached": got, "error_m": err, "stalled": stalled}
