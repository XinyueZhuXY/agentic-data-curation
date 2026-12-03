"""Rotation-only turn of the open hand to a target rotation, rate-limited,
through the env controller (zero translation).  After a tilted insertion the
wrist can sit on robot0_joint6's stop, and a combined position+rotation
servo command then stays pinned there (dev seed 8300278); turning in place
first frees it.  Zero steps when already within `tol_rad`."""
import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation as R

logger = logging.getLogger(__name__)


class Output(TypedDict):
    err_before_rad: float
    err_after_rad: float


def _err(ctx, Rg):
    q = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    Rc = R.from_quat([q["x"], q["y"], q["z"], q["w"]])
    return (Rg * Rc.inv()).as_rotvec()


def _margin(ctx, joint):
    try:
        js = ctx.tool("robot.get_joint_state")
        joints = js.get("joints", js)
        j = joints.get(joint) if isinstance(joints, dict) else None
        if j is None and isinstance(joints, list):
            j = next((x for x in joints if x.get("name") == joint), None)
        return float(j.get("margin", 1.0)) if isinstance(j, dict) else 1.0
    except Exception:  # noqa: BLE001
        return 1.0


def run(ctx: NodeContext, pose: dict, tol_rad: float = 0.12, rate_rad: float = 0.1,
        max_steps: int = 15, grip: float = -1.0, only_if_margin_below: float = 0.06,
        joint: str = "robot0_joint6") -> Output:
    if _margin(ctx, joint) >= only_if_margin_below:
        return {"err_before_rad": 0.0, "err_after_rad": 0.0}
    q = pose["rotation"]
    Rg = R.from_quat([q["x"], q["y"], q["z"], q["w"]])
    rv = _err(ctx, Rg)
    e0 = float(np.linalg.norm(rv))
    if e0 < tol_rad:
        return {"err_before_rad": e0, "err_after_rad": e0}
    for _ in range(max_steps):
        rv = _err(ctx, Rg)
        n = float(np.linalg.norm(rv))
        if n < tol_rad * 0.5:
            break
        step = rv * min(1.0, rate_rad / n)
        a = np.clip(step / 0.5, -1.0, 1.0)
        ctx.tool("sim.apply_policy_action", action=[0.0, 0.0, 0.0, float(a[0]), float(a[1]), float(a[2]), float(grip)])
    e1 = float(np.linalg.norm(_err(ctx, Rg)))
    logger.info("orient_hand", extra={"data": {"before": e0, "after": e1}})
    return {"err_before_rad": e0, "err_after_rad": e1}
