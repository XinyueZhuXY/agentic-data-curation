"""Straight-down descend onto the grasp pose, tolerant of a stall at contact.

The Cartesian servo raises when it stops making progress, which is what it
does when the finger pads touch the table or the box a few millimetres before
the commanded height. That is a successful approach, not a failure, so the
hand's own reading decides: within ``xy_tol_m`` of the grasp XY and within
``z_tol_m`` of the commanded height the descend counts as arrived.
"""

import logging
import math
from typing import Any, TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    reached: dict[str, float]
    stalled: bool
    error_m: float


def run(ctx: NodeContext, pose: dict[str, Any], xy_tol_m: float = 0.012, z_tol_m: float = 0.02) -> Output:
    stalled = False
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    except Exception as exc:  # noqa: BLE001
        stalled = True
        logger.info("[descend] servo stopped early: %s", str(exc)[:300])
    got = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    want = pose["position"]
    dxy = math.hypot(float(got["x"]) - float(want["x"]), float(got["y"]) - float(want["y"]))
    dz = float(got["z"]) - float(want["z"])
    err = math.sqrt(dxy * dxy + dz * dz)
    if dxy > xy_tol_m or abs(dz) > z_tol_m:
        raise RuntimeError(f"descend did not arrive: xy off {dxy * 1000:.0f} mm, z off {dz * 1000:+.0f} mm "
                           f"(reached {got['x']:.3f}, {got['y']:.3f}, {got['z']:.3f})")
    return {"reached": {k: float(got[k]) for k in ("x", "y", "z")}, "stalled": stalled, "error_m": err}
