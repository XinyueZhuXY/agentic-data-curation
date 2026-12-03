"""Run the lid-closing waypoints: over the lid, down behind it, sweep, press.

Each leg is one ``robot.go_to_pose`` servo. The sweep and the press are
contact moves - pushing the lid, then pressing it onto the pod - so a stall
there is expected and caught; the hand's reading after each leg is logged.
A leg that cannot get near its target in free space (the over/behind legs)
raises with the measured miss.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    legs: list


def _leg(ctx: NodeContext, name: str, pose: dict, tol: float, max_steps: int, free: bool, legs: list) -> None:
    note = "ok"
    try:
        ctx.tool("robot.go_to_pose", pose=pose, tolerance=float(tol), max_steps=int(max_steps))
    except Exception as exc:  # noqa: BLE001
        note = str(exc)[:160]
    hand = ctx.tool("robot.get_ee_pose")["pose"]
    p = np.array([hand["position"][k] for k in "xyz"])
    t = np.array([pose["position"][k] for k in "xyz"])
    err = float(np.linalg.norm(p - t))
    legs.append({"leg": name, "err_mm": round(err * 1000, 1), "at": p.round(4).tolist(), "note": note})
    if free and err > 0.03:
        logger.info("push_lid", extra={"data": {"legs": legs}})
        raise RuntimeError(f"push_lid: {name} leg stopped {err * 1000:.0f} mm from its target ({note})")


def run(
    ctx: NodeContext,
    over_pose: dict,
    behind_pose: dict,
    sweep_pose: dict,
    front_pose: dict,
    press_pose: dict,
    clear_pose: dict,
) -> Output:
    legs: list = []
    hand = ctx.tool("robot.get_ee_pose")["pose"]
    rise = {"position": dict(hand["position"]), "rotation": dict(over_pose["rotation"])}
    rise["position"]["z"] = max(float(hand["position"]["z"]), float(over_pose["position"]["z"]))
    _leg(ctx, "rise", rise, 0.01, 40, True, legs)
    _leg(ctx, "over", over_pose, 0.008, 80, True, legs)
    _leg(ctx, "behind", behind_pose, 0.005, 50, True, legs)
    _leg(ctx, "sweep", sweep_pose, 0.005, 60, False, legs)
    _leg(ctx, "front", front_pose, 0.005, 30, False, legs)
    _leg(ctx, "press", press_pose, 0.004, 30, False, legs)
    _leg(ctx, "clear", clear_pose, 0.01, 40, False, legs)
    logger.info("push_lid", extra={"data": {"legs": legs}})
    return {"legs": legs}
