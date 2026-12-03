"""Lower the aligned pod straight down into the cup.

Keeps the XY command that the alignment loop ended on (the one whose look put
the pod's axis on the holder's), changing only the height, so the pod goes
down the holder's axis until its bottom is ``insert_depth`` below the rim
(the registered bottom offset gives the hand height). The fingertips, high on
the pod, stay above the rim. The hand's stop and XY drift are logged.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    hand_pose: dict
    stop_short_m: float
    xy_error_m: float


def run(ctx: NodeContext, command_pose: dict, pod_off: dict, rim_z: float, insert_depth: float = 0.022,
        max_steps: int = 40) -> Output:
    z = float(rim_z) - insert_depth - float(pod_off["z"])
    target = {"position": {"x": float(command_pose["position"]["x"]), "y": float(command_pose["position"]["y"]),
                           "z": z}, "rotation": dict(command_pose["rotation"])}
    note = "ok"
    try:
        ctx.tool("robot.go_to_pose", pose=target, tolerance=0.002, max_steps=int(max_steps))
    except Exception as exc:  # noqa: BLE001
        note = str(exc)[:200]
    hand = ctx.tool("robot.get_ee_pose")["pose"]
    q = np.array([hand["position"][k] for k in "xyz"])
    short = float(q[2] - z)
    xy_err = float(np.hypot(q[0] - target["position"]["x"], q[1] - target["position"]["y"]))
    logger.info("descend", extra={"data": {"stop_short_mm": round(short * 1000, 2),
                                           "xy_err_mm": round(xy_err * 1000, 2), "note": note}})
    return {"hand_pose": hand, "stop_short_m": short, "xy_error_m": xy_err}
