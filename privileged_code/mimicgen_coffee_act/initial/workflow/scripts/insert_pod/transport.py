"""Carry the held pod from the table to the transit pose above the holder.

Lift straight up first (the pod leaves the table without dragging), then one
servo move to the transit pose, whose height already clears the rim. The
machine body sits behind the holder, never between the pod's side of the
table and the holder, so the straight move is clear.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    hand_pose: dict
    error_m: float


def _go(ctx: NodeContext, pose: dict, tol: float, max_steps: int) -> str:
    try:
        ctx.tool("robot.go_to_pose", pose=pose, tolerance=float(tol), max_steps=int(max_steps))
        return "ok"
    except Exception as exc:  # noqa: BLE001 - measured below
        return str(exc)[:200]


def run(ctx: NodeContext, transit_pose: dict, lift_m: float = 0.08) -> Output:
    hand = ctx.tool("robot.get_ee_pose")["pose"]
    up = {"position": dict(hand["position"]), "rotation": dict(transit_pose["rotation"])}
    up["position"]["z"] = float(hand["position"]["z"]) + lift_m
    n1 = _go(ctx, up, 0.01, 40)
    n2 = _go(ctx, transit_pose, 0.004, 120)
    hand = ctx.tool("robot.get_ee_pose")["pose"]
    p = np.array([hand["position"][k] for k in "xyz"])
    t = np.array([transit_pose["position"][k] for k in "xyz"])
    err = float(np.linalg.norm(p - t))
    logger.info("transport", extra={"data": {"err_mm": round(err * 1000, 2), "lift": n1, "transit": n2}})
    if err > 0.02:
        raise RuntimeError(f"transport: hand {err * 1000:.1f} mm from transit pose ({n2})")
    return {"hand_pose": hand, "error_m": err}
