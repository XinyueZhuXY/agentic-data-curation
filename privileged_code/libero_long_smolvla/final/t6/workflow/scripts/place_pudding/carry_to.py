"""Lift + lateral move above the drop pose (transporting-objects' waypoint_move).

Leg 1 lifts straight up at the current XY to ``max(above_pose.z, ee_z +
min_lift)``; leg 2 translates at that height to the drop XY. Both legs are the
connector's TCP-aware ``robot.go_to_pose_cartesian`` and keep the wrist
rotation of ``above_pose`` (the grasp rotation). The hand's own reading is
checked after the lateral leg; a leg that stops more than ``tol_m`` short
raises so the subgraph routes to ``blocked`` instead of releasing off-target.
"""

from typing import TypedDict

import numpy as np
from gap import NodeContext
from gap_core.errors import PlanningFailed
from gap_core.types import Se3Pose


class Output(TypedDict):
    flown_z: float
    arrival_error_m: float


def run(
    ctx: NodeContext,
    above_pose: Se3Pose,
    min_lift: float = 0.03,
    tol_m: float = 0.03,
) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    z = max(float(above_pose["position"]["z"]), float(ee["z"]) + float(min_lift))
    rot = dict(above_pose["rotation"])
    ctx.tool("robot.go_to_pose_cartesian",
             pose={"position": {"x": float(ee["x"]), "y": float(ee["y"]), "z": z}, "rotation": rot})
    target = {"x": float(above_pose["position"]["x"]), "y": float(above_pose["position"]["y"]), "z": z}
    ctx.tool("robot.go_to_pose_cartesian", pose={"position": target, "rotation": rot})
    now = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    err = float(np.linalg.norm([now[k] - target[k] for k in ("x", "y", "z")]))
    if err > tol_m:
        raise PlanningFailed(f"carry_to: stopped {err * 1000:.0f} mm from the point above the drop")
    return {"flown_z": z, "arrival_error_m": err}
