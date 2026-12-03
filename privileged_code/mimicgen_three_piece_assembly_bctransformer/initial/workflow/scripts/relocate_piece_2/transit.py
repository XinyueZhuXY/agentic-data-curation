"""Collision-aware transit to a grasp hover.

The straight servo path from wherever the hand is to a low, tilted hover
can sweep through a standing part (dev seed 8300004: the approach to a far
piece_1 knocked piece_2, 0.16 m tall, over at step 13).  If the straight xy
path passes within `clearance_m` of any listed obstacle, first go to the
hover's xy at `safe_tcp_z`; otherwise do nothing (zero steps)."""
import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    used: bool


def _seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def run(ctx: NodeContext, pose: dict, obstacles: list, clearance_m: float = 0.13,
        safe_tcp_z: float = 0.19, max_steps: int = 30) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    ax, ay = float(ee["x"]), float(ee["y"])
    bx, by, bz = (float(pose["position"][k]) for k in "xyz")
    hit = []
    for name in obstacles:
        p = ctx.tool("sim.get_object_pose", object_name=name)["pose"]["position"]
        d = _seg_dist(float(p["x"]), float(p["y"]), ax, ay, bx, by)
        if d < clearance_m:
            hit.append((name, round(d, 3)))
    if not hit or bz >= safe_tcp_z:
        return {"used": False}
    z = max(safe_tcp_z, float(ee["z"]))
    try:
        ctx.tool("robot.go_to_pose", pose={"position": {"x": bx, "y": by, "z": z}, "rotation": pose["rotation"]},
                 tolerance=0.015, max_steps=int(max_steps))
    except Exception as exc:  # noqa: BLE001
        logger.warning("stall", extra={"data": {"msg": str(exc)[:300]}})
    logger.info("transit", extra={"data": {"hit": hit}})
    return {"used": True}
