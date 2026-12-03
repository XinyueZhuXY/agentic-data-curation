"""Move the jaws with the arm at rest, and read the jaw gap.

``robot.close_gripper``/``open_gripper`` settle for a fixed, long time. Here
the jaw target is set without settling and the simulation is stepped only
until the fingers stop (jaw gap unchanged between two short waits). The arm
is expected to be at rest already (it came to rest after its last move), so
the zero arm action during the wait leaves it in place.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    jaw_gap_m: float
    hand_pose: dict
    drift_m: float
    steps: int


def _read(ctx: NodeContext) -> tuple[float, dict]:
    arm = ctx.tool("robot.get_observation")["arms"][0]
    return float(abs(arm["proprio_state"][6]) + abs(arm["proprio_state"][7])), arm["ee_pose"]


def run(ctx: NodeContext, fraction: float, step: int = 2, max_steps: int = 16, min_steps: int = 6) -> Output:
    gap0, start = _read(ctx)
    ctx.tool("robot.set_grip", fraction=float(fraction), settle_steps=0)
    prev, gap, end, n = gap0, gap0, start, 0
    while n < max_steps:
        ctx.tool("robot.wait_steps", steps=int(step))
        n += int(step)
        gap, end = _read(ctx)
        if n >= min_steps and abs(gap - prev) < 0.0002:
            break
        prev = gap
    drift = float(np.linalg.norm([end["position"][k] - start["position"][k] for k in "xyz"]))
    logger.info("grip", extra={"data": {"fraction": fraction, "jaw_gap_mm": round(gap * 1000, 1),
                                        "hand_drift_mm": round(drift * 1000, 2), "steps": n}})
    return {"jaw_gap_m": gap, "hand_pose": end, "drift_m": drift, "steps": n}
