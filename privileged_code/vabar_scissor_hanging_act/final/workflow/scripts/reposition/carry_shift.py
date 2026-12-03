"""Carry the pinched scissors a short way along the bench and set them down.

Up ``carry_height_m``, along ``shift_dir`` by ``shift_m``, back down, open,
and clear upward -- all as short straight Cartesian legs holding the wrist.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    final_pose: dict[str, Any]


def _legs(ctx, p0, p1, rot, leg):
    n = int(max(1, np.ceil(np.linalg.norm(p1 - p0) / leg)))
    for i in range(1, n + 1):
        p = p0 + (p1 - p0) * (i / n)
        ctx.tool("robot.go_to_pose_cartesian", pose={"position": {"x": p[0], "y": p[1], "z": p[2]}, "rotation": rot})


def run(ctx: NodeContext, shift_m: float, shift_dir: dict, carry_height_m: float = 0.015,
        leg_m: float = 0.01, clear_m: float = 0.08) -> Output:
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    rot = dict(cur["rotation"])
    p0 = np.array([cur["position"][k] for k in "xyz"])
    d = np.array([shift_dir["x"], shift_dir["y"], 0.0])
    up = p0 + np.array([0, 0, carry_height_m])
    over = up + shift_m * d
    down = over - np.array([0, 0, carry_height_m - 0.002])
    _legs(ctx, p0, up, rot, leg_m)
    _legs(ctx, up, over, rot, leg_m)
    _legs(ctx, over, down, rot, leg_m)
    ctx.tool("robot.open_gripper", settle_steps=30)
    _legs(ctx, down, down + np.array([0, 0, clear_m]), rot, 0.03)
    final = ctx.tool("robot.get_ee_pose")["pose"]
    log.info("carry", extra={"data": {"shift_m": shift_m}})
    return {"final_pose": final}
