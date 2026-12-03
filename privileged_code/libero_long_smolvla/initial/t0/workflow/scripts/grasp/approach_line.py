"""Approach the pre-rotated hover above the target: level, then straight down.

The ``approach`` leg of the grasping skills (``approach_above``: lift,
translate, then act at a safe height) with ``robot.go_to_pose_cartesian``
legs instead of joint-space ``robot.go_to_pose`` swings:

1. translate level at ``max(current z, hover z)`` to above the target XY;
2. descend straight down to the hover.

Two legs rather than one diagonal line because the connector's Cartesian
servo saturates each axis separately - a single diagonal command drops the
hand as fast as it travels sideways, which dragged the open fingers through
the basket rim the hand had just released over. A level leg keeps the height
it starts with (the carry height after a release, the home height at the
start). Each leg is checked against the hand's own reading; a miss gets one
``robot.go_to_pose`` retry before it raises with the measured error.
"""

import logging
import math
from typing import Any, TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    final_pose: dict
    position_error_m: float


def _leg(ctx: NodeContext, x: float, y: float, z: float, rotation: dict, tolerance_m: float) -> tuple[dict, float]:
    pose = {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": rotation}
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    except Exception as exc:  # noqa: BLE001 - a stalled line still leaves the hand somewhere useful
        logger.info("approach leg stalled: %s", exc)
    actual = ctx.tool("robot.get_ee_pose")["pose"]
    a = actual["position"]
    err = math.dist((a["x"], a["y"], a["z"]), (x, y, z))
    if err > tolerance_m:
        logger.info("approach leg missed by %.1f mm, retrying with go_to_pose", err * 1000)
        ctx.tool("robot.go_to_pose", pose=pose)
        actual = ctx.tool("robot.get_ee_pose")["pose"]
        a = actual["position"]
        err = math.dist((a["x"], a["y"], a["z"]), (x, y, z))
    if err > tolerance_m:
        raise RuntimeError(f"approach leg to ({x:.3f}, {y:.3f}, {z:.3f}) missed by {err * 1000:.1f} mm")
    return actual, err


def run(ctx: NodeContext, pose: dict[str, Any], tolerance_m: float = 0.012) -> Output:
    here = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    p, rotation = pose["position"], pose["rotation"]
    level_z = max(float(here["z"]), float(p["z"]))
    _leg(ctx, p["x"], p["y"], level_z, rotation, tolerance_m)
    actual, err = _leg(ctx, p["x"], p["y"], p["z"], rotation, tolerance_m)
    return {"final_pose": actual, "position_error_m": err}
