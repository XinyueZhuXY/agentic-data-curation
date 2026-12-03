"""Straight, orientation-locked descent from the hover to the grasp pose; reports the arrival error."""

import logging
from typing import Any, TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    ee_pose_at_grasp: dict[str, Any]
    arrival_error_m: float


def run(ctx: NodeContext, grasp_pose: dict[str, Any], tolerance_m: float = 0.012) -> Output:
    ctx.tool("robot.go_to_pose_cartesian", pose=grasp_pose)
    actual = ctx.tool("robot.get_ee_pose")["pose"]
    p, q = actual["position"], grasp_pose["position"]
    err = sum((p[k] - q[k]) ** 2 for k in ("x", "y", "z")) ** 0.5
    log.info("descend", extra={"data": {"error_m": err, "z_err_m": p["z"] - q["z"]}})
    if err > tolerance_m:
        raise RuntimeError(f"descent to knob stopped {err * 1000:.1f} mm from the grasp pose (dz {1000 * (p['z'] - q['z']):.1f} mm)")
    return {"ee_pose_at_grasp": actual, "arrival_error_m": float(err)}
