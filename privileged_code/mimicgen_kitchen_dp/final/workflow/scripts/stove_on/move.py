"""Move the hand to one pose: a joint-space IK move or a straight Cartesian line.

``allow_stall`` is for legs that end in contact (pushing a switch, setting
a pot down): there the servo stalling against the object is the expected
end of the leg, so the stall is logged and the reached pose returned
instead of raised. Any other failure always raises.

``via_radius``: the servo moves the hand roughly straight, and a straight
path between two poses on either side of the arm's column passes close to
it, where the elbow (joint 4) runs out of fold at table height. When the
path from the current hand position would come nearer the column than this,
the hand first goes to a waypoint this far out, midway in azimuth, at the
higher of the two heights.
"""

import logging
import math
from typing import Any, TypedDict

from gap import NodeContext

_log = logging.getLogger(__name__)


class Output(TypedDict):
    reached: dict
    stalled: bool
    error_m: float


def _closest_radius(p0: tuple, p1: tuple) -> float:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n2 = dx * dx + dy * dy
    s = 0.0 if n2 < 1e-12 else max(0.0, min(1.0, -(p0[0] * dx + p0[1] * dy) / n2))
    return math.hypot(p0[0] + s * dx, p0[1] + s * dy)


def _via(ctx: NodeContext, pose: dict, via_radius: float) -> dict | None:
    ee = ctx.tool("robot.get_ee_pose", arm_id=0)["pose"]["position"]
    q = pose["position"]
    p0, p1 = (ee["x"], ee["y"]), (q["x"], q["y"])
    closest = _closest_radius(p0, p1)
    if closest >= via_radius:
        return None
    a0, a1 = math.atan2(p0[1], p0[0]), math.atan2(p1[1], p1[0])
    da = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
    a = a0 + 0.5 * da
    via = {"position": {"x": via_radius * math.cos(a), "y": via_radius * math.sin(a), "z": max(ee["z"], q["z"])},
           "rotation": dict(pose["rotation"])}
    _log.info("via", extra={"data": {"from": p0, "to": p1, "closest_m": round(closest, 3), "via": via["position"]}})
    return via


def run(ctx: NodeContext, pose: dict, line: bool = False, allow_stall: bool = False,
        tolerance: float = 0.0, max_steps: int = 0, via_radius: float = 0.0) -> Output:
    stalled = False
    try:
        if via_radius > 0.0:
            via = _via(ctx, pose, float(via_radius))
            if via is not None:
                ctx.tool("robot.go_to_pose", pose=via)
        if line:
            ctx.tool("robot.go_to_pose_cartesian", pose=pose)
        else:
            ctx.tool("robot.go_to_pose", pose=pose, tolerance=float(tolerance), max_steps=int(max_steps))
    except Exception as exc:  # noqa: BLE001 - the servo reports a stall as a tool error
        if not (allow_stall and ("stalled" in str(exc) or "did not converge" in str(exc))):
            raise
        stalled = True
        _log.info("stalled in contact", extra={"data": {"why": str(exc)[:300]}})
    ee = ctx.tool("robot.get_ee_pose", arm_id=0)["pose"]
    p, q = ee["position"], pose["position"]
    err = ((p["x"] - q["x"]) ** 2 + (p["y"] - q["y"]) ** 2 + (p["z"] - q["z"]) ** 2) ** 0.5
    _log.info("move", extra={"data": {"target": q, "reached": p, "err_m": round(err, 4), "stalled": stalled}})
    return {"reached": ee, "stalled": stalled, "error_m": float(err)}
