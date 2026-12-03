"""One arm leg to a pose, by IK servo or by a straight Cartesian line.

A step budget (max_steps) keeps the leg inside the episode's 100 control
steps. Arrival is the hand's own pose reading against the command; with
tolerate_miss the leg reports the residual instead of raising (used for
contact legs such as setting the peg on the table, where the table stops the
hand short of the command).
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    reached: bool
    pos_err_m: float
    rot_err_deg: float
    achieved: dict[str, Any]
    error: str


def _m(p: dict[str, Any]) -> np.ndarray:
    r, t = p["rotation"], p["position"]
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    out[:3, 3] = [t["x"], t["y"], t["z"]]
    return out


def run(
    ctx: NodeContext,
    pose: dict[str, Any],
    mode: str = "ik",
    max_steps: int = 0,
    tolerance: float = 0.0,
    tolerate_miss: bool = False,
    pos_tol_m: float = 0.01,
    rot_tol_deg: float = 6.0,
) -> Output:
    error = ""
    try:
        if mode == "cartesian":
            ctx.tool("robot.go_to_pose_cartesian", pose=pose)
        else:
            ctx.tool("robot.go_to_pose", pose=pose, max_steps=int(max_steps), tolerance=float(tolerance))
    except Exception as exc:  # the servo's own non-convergence report
        error = str(exc)[:400]
    got = ctx.tool("robot.get_ee_pose")["pose"]
    a, t = _m(got), _m(pose)
    dp = float(np.linalg.norm(a[:3, 3] - t[:3, 3]))
    da = float(np.degrees(Rotation.from_matrix(a[:3, :3].T @ t[:3, :3]).magnitude()))
    reached = dp <= pos_tol_m and da <= rot_tol_deg
    log.info("leg", extra={"data": {"mode": mode, "pos_err_mm": dp * 1000, "rot_err_deg": da, "error": error,
                                    "z": a[2, 3]}})
    if not reached and not tolerate_miss:
        raise RuntimeError(f"leg missed by {dp * 1000:.1f} mm / {da:.1f} deg: {error}")
    return {"reached": reached, "pos_err_m": dp, "rot_err_deg": da, "achieved": got, "error": error}
