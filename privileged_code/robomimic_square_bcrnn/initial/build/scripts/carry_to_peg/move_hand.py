"""One servo leg to a hand pose, reporting how close it actually got.

A contact stall is an expected motion outcome on this OSC connector
(robot.go_to_pose raises after 25 non-improving ticks), so the leg never fails
on a short arrival: it records the stall, returns the residual and routes
`moved`; the caller's gate decides from task state whether that was enough.
"""

import logging
import math
from typing import TypedDict

from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    residual_m: float
    residual_deg: float
    stalled: bool


def _q(d: dict) -> list[float]:
    return [float(d["x"]), float(d["y"]), float(d["z"]), float(d["w"])]


def run(ctx: NodeContext, pose: dict, cartesian: bool = False, tolerance: float = 0.0,
        max_steps: int = 0) -> Output:
    stalled = False
    note = ""
    try:
        if cartesian:
            ctx.tool("robot.go_to_pose_cartesian", pose=pose)
        else:
            kw = {}
            if tolerance > 0.0:
                kw["tolerance"] = float(tolerance)
            if max_steps > 0:
                kw["max_steps"] = int(max_steps)
            ctx.tool("robot.go_to_pose", pose=pose, **kw)
    except Exception as exc:  # noqa: BLE001 - a stall is an outcome, verified from state below
        msg = str(exc)
        if "stall" not in msg and "budget" not in msg and "ticks" not in msg:
            raise
        stalled = True
        note = msg[:240]
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    goal = pose["position"]
    res = math.sqrt(sum((float(ee["position"][k]) - float(goal[k])) ** 2 for k in "xyz"))
    rot_err = (Rotation.from_quat(_q(ee["rotation"])).inv() * Rotation.from_quat(_q(pose["rotation"])))
    deg = math.degrees(rot_err.magnitude())
    log.info("move", extra={"data": {"residual_m": round(res, 4), "residual_deg": round(deg, 2),
                                     "stalled": stalled, "note": note}})
    return {"route": "moved", "residual_m": res, "residual_deg": deg, "stalled": stalled}
