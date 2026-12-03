"""Drive the hand through a list of poses, one bounded servo leg each.

Each leg is robot.go_to_pose with a per-leg step cap and a loose arrival
tolerance, so the hand keeps moving along the path instead of settling at every
waypoint; the last leg uses the tight tolerance. A leg that stops short (the
servo reports it) is logged, not fatal: the next leg continues from wherever the
hand is. The final residual is returned for the caller to judge.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    final_pos_err_m: float
    achieved: dict[str, Any]
    legs: list


def run(
    ctx: NodeContext,
    waypoints: list,
    leg_max_steps: int = 8,
    leg_tolerance: float = 0.015,
    final_max_steps: int = 12,
    final_tolerance: float = 0.0,
) -> Output:
    legs = []
    for i, wp in enumerate(waypoints):
        last = i == len(waypoints) - 1
        err = ""
        try:
            ctx.tool("robot.go_to_pose", pose=wp, max_steps=int(final_max_steps if last else leg_max_steps),
                     tolerance=float(final_tolerance if last else leg_tolerance))
        except Exception as exc:
            err = str(exc)[:200]
        got = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        tgt = wp["position"]
        d = float(np.linalg.norm([got[k] - tgt[k] for k in ("x", "y", "z")]))
        legs.append({"i": i, "err_mm": round(d * 1000, 1), "z": round(float(got["z"]), 4), "msg": err[:120]})
    log.info("path", extra={"data": {"legs": legs}})
    final = ctx.tool("robot.get_ee_pose")["pose"]
    return {"final_pos_err_m": legs[-1]["err_mm"] / 1000.0 if legs else 0.0, "achieved": final, "legs": legs}
