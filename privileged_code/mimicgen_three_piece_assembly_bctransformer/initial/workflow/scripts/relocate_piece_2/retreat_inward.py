"""After release, take the open hand back to a comfortable radius and height
(a stretched arm left at the workspace edge traps joint4 on its stop for the
next motion).  Purely a hand move; the part is already released and the
fingers have been raised clear of it by the release retract."""
import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    radius_m: float


def run(ctx: NodeContext, max_radius_m: float = 0.60, z: float = 0.20, escape_margin: float = 0.03,
        escape_drop_m: float = 0.015, escape_tilt_steps: int = 8,
        escape_rate: float = 0.05) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    p = ee["position"]
    x, y = float(p["x"]), float(p["y"])
    r = math.hypot(x, y)
    if r > max_radius_m:
        x, y = x * max_radius_m / r, y * max_radius_m / r
    zz = max(float(p["z"]), z)
    z_first = float(p["z"])
    # elbow on its stop at the workspace edge (dev seeds 8200016/028): any
    # level or rising move stays trapped there, a slight descent frees it, so
    # the first inward leg drops `escape_drop_m` (fingertips start ~1 cm above
    # piece_1's ridge after the release rise)
    try:
        js = ctx.tool("robot.get_joint_state")
        joints = js.get("joints", js)
        j4 = joints.get("robot0_joint4") if isinstance(joints, dict) else None
        if j4 is None and isinstance(joints, list):
            j4 = next((j for j in joints if j.get("name") == "robot0_joint4"), None)
        margin = float(j4.get("margin", 1.0)) if isinstance(j4, dict) else 1.0
    except Exception as exc:  # noqa: BLE001
        margin = 1.0
        logger.warning("joint_state unavailable", extra={"data": {"msg": str(exc)[:200]}})
    if margin < escape_margin and r > max_radius_m:
        z_first = float(p["z"]) - escape_drop_m
        # tilt the open hand outward in place (fingertips away from the arm):
        # the wrist centre moves toward the column and the straight elbow
        # comes off its stop, after which the inward retreat can move
        ux, uy = float(p["x"]) / r, float(p["y"]) / r
        for _ in range(escape_tilt_steps):
            ctx.tool("sim.apply_policy_action",
                     action=[0.0, 0.0, 0.0, uy * escape_rate / 0.5, -ux * escape_rate / 0.5, 0.0, -1.0])
        ee = ctx.tool("robot.get_ee_pose")["pose"]
    logger.info("retreat", extra={"data": {"j4_margin": margin, "r": r}})
    # inward first at the current height (rising first at the reach limit is
    # what straightens the elbow onto its stop), then up
    for goal in ({"x": x, "y": y, "z": z_first}, {"x": x, "y": y, "z": zz}):
        try:
            ctx.tool("robot.go_to_pose", pose={"position": goal, "rotation": ee["rotation"]},
                     tolerance=0.02, max_steps=30)
        except Exception as exc:  # noqa: BLE001
            logger.warning("stall", extra={"data": {"msg": str(exc)[:400]}})
    q = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    return {"radius_m": math.hypot(float(q["x"]), float(q["y"]))}
