"""Rise, turn the wrist in place, cross at a safe height, come down to the hover.

grasping-with-planner's approach_above, without cuRobo: a single
``robot.go_to_pose`` from wherever the last placement left the hand blends a
large wrist turn with a long, dipping joint-space path, and on this cell that
sweep swung the hand through the basket rim. Here every leg is separate:

1. straight up to ``safe_z`` (when below it), at the current rotation;
2. turn to the grasp rotation in place (``robot.go_to_pose`` at the same point);
3. straight line across at ``safe_z`` to above the hover point;
4. straight down to the hover pose.
"""

import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    reached: dict
    error_m: float


def _pose(x: float, y: float, z: float, rot: dict) -> dict:
    return {"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": dict(rot)}


def _cart(ctx: NodeContext, pose: dict) -> None:
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    except Exception as exc:  # noqa: BLE001
        logger.info("approach leg stalled", extra={"data": {"error": str(exc)[:300]}})


def run(ctx: NodeContext, align_pose: dict, safe_z: float = 0.30, turn_tol_deg: float = 10.0) -> Output:
    now = ctx.tool("robot.get_ee_pose")["pose"]
    p, r0 = now["position"], now["rotation"]
    goal = align_pose["position"]
    rot = align_pose["rotation"]
    z = max(float(safe_z), float(goal["z"]))
    far = math.hypot(float(goal["x"]) - float(p["x"]), float(goal["y"]) - float(p["y"])) > 0.03
    if far and float(p["z"]) < z - 0.01:
        _cart(ctx, _pose(p["x"], p["y"], z, r0))
    else:
        z = float(p["z"]) if far else z
    dot = abs(sum(float(r0[k]) * float(rot[k]) for k in ("w", "x", "y", "z")))
    turn = math.degrees(2.0 * math.acos(min(1.0, dot)))
    if far and turn > turn_tol_deg:
        here = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        ctx.tool("robot.go_to_pose", pose=_pose(here["x"], here["y"], here["z"], rot))
    if far:
        _cart(ctx, _pose(goal["x"], goal["y"], z, rot))
    ctx.tool("robot.go_to_pose", pose=_pose(goal["x"], goal["y"], goal["z"], rot))
    reached = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    err = math.sqrt(sum((float(reached[k]) - float(goal[k])) ** 2 for k in ("x", "y", "z")))
    logger.info("approach", extra={"data": {"turn_deg": turn, "safe_z": z, "error_m": err}})
    if err > 0.02:
        raise RuntimeError(f"approach stopped {err:.3f} m from the hover pose")
    return {"reached": dict(reached), "error_m": float(err)}
