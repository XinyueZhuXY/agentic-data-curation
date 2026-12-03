"""Bring a peg whose far end lies out of reach back toward the robot, then grip it near its end.

A hand pointing down reaches the table only so far from the base, so a peg lying
further out is first gripped further in (refine_top_down_grasp). Standing it up
from there would push the long part above the grip into the palm, so the peg is
dragged back along its own axis by the extra length, the jaws are eased just off
it, the hand slides back out along the peg to the same place (now grip_in from
the end) and the jaws close again. A peg already gripped near its end is left as
it is (no tool call).
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    far_end: dict[str, float]
    grip_in_m: float
    dragged_m: float


def _shift(pose: dict[str, Any], d: np.ndarray) -> dict[str, Any]:
    p = pose["position"]
    return {"position": {"x": float(p["x"] + d[0]), "y": float(p["y"] + d[1]), "z": float(p["z"])},
            "rotation": dict(pose["rotation"])}


def run(
    ctx: NodeContext,
    far_end: dict[str, float],
    peg_axis: dict[str, float],
    grip_in_m: float,
    target_grip_in_m: float = 0.03,
    min_drag_m: float = 0.004,
    loose_fraction: float = 0.7,
    close_fraction: float = 0.63,
    leg_max_steps: int = 8,
    grip_settle: int = 3,
    loose_settle: int = 2,
) -> Output:
    drag = float(grip_in_m - target_grip_in_m)
    if drag < min_drag_m:
        return {"far_end": dict(far_end), "grip_in_m": float(grip_in_m), "dragged_m": 0.0}
    ax = np.array([peg_axis["x"], peg_axis["y"], 0.0])
    ax /= np.linalg.norm(ax)
    start = ctx.tool("robot.get_ee_pose")["pose"]
    try:
        ctx.tool("robot.go_to_pose", pose=_shift(start, -drag * ax), max_steps=int(leg_max_steps))
    except Exception as exc:
        log.info("drag", extra={"data": {"msg": str(exc)[:160]}})
    moved = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    got = float((np.array([moved["x"], moved["y"]]) - np.array([start["position"]["x"], start["position"]["y"]])) @ -ax[:2])
    ctx.tool("robot.set_grip", fraction=float(loose_fraction), settle_steps=int(loose_settle))
    try:
        ctx.tool("robot.go_to_pose", pose=start, max_steps=int(leg_max_steps))
    except Exception as exc:
        log.info("slide", extra={"data": {"msg": str(exc)[:160]}})
    ctx.tool("robot.set_grip", fraction=float(close_fraction), settle_steps=int(grip_settle))
    far = np.array([far_end["x"], far_end["y"]]) - got * ax[:2]
    log.info("regrip", extra={"data": {"drag_m": drag, "dragged_m": got}})
    return {"far_end": {"x": float(far[0]), "y": float(far[1]), "z": float(far_end.get("z", 0.0))},
            "grip_in_m": float(grip_in_m - got), "dragged_m": got}
