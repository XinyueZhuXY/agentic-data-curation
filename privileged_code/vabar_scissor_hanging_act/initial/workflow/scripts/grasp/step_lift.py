"""Raise the pinched scissors straight up in short Cartesian legs.

The jaws act as a pivot: as the hand rises, the scissors swing about the jaw
line until they dangle handle-up below the fingers. Short legs with a dwell
let the swing settle instead of jerking the pinch.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    final_pose: dict[str, Any]
    gripper_fraction: float


def run(ctx: NodeContext, rise_m: float = 0.20, leg_m: float = 0.01, dwell_steps: int = 5) -> Output:
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    p0 = np.array([cur["position"][k] for k in "xyz"])
    n = int(np.ceil(rise_m / leg_m))
    fr = []
    for i in range(1, n + 1):
        p = p0 + np.array([0.0, 0.0, rise_m * i / n])
        ctx.tool("robot.go_to_pose_cartesian",
                 pose={"position": {"x": p[0], "y": p[1], "z": p[2]}, "rotation": dict(cur["rotation"])})
        if dwell_steps:
            ctx.tool("robot.wait_steps", steps=dwell_steps)
        if i % 5 == 0:
            fr.append(round(float(ctx.tool("robot.get_gripper")["position"]), 3))
    final = ctx.tool("robot.get_ee_pose")["pose"]
    g = float(ctx.tool("robot.get_gripper")["position"])
    log.info("step_lift", extra={"data": {"fractions": fr, "final": g}})
    return {"final_pose": final, "gripper_fraction": g}
