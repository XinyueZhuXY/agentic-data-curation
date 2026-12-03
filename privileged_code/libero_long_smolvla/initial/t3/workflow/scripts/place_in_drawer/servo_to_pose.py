"""One hand motion to a pose, judged by where the hand actually came to rest.

``robot.go_to_pose`` / ``robot.go_to_pose_cartesian`` raise when the OSC servo stalls,
which on this arm happens a few millimetres short of the goal (the orientation and
position share one solve), and after a contact. A stall is retried once from where
the hand stopped; the leg then counts as arrived when the hand's own reading
(``robot.get_ee_pose``) is within ``tol_m`` of the goal, and raises with the
measured miss otherwise.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.errors import PlanningFailed
from gap_core.types import Se3Pose


class Output(TypedDict):
    reached: dict[str, float]
    miss_m: float
    retries: int


def _vec(v: Any) -> np.ndarray:
    return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)


def run(ctx: NodeContext, pose: Se3Pose, linear: bool = False, tol_m: float = 0.015, retries: int = 1,
        tolerance: float = 0.0, max_steps: int = 0) -> Output:
    """``tolerance`` / ``max_steps`` are passed to ``robot.go_to_pose`` (non-linear legs) so a
    leg that only has to come within a few millimetres stops there instead of creeping."""
    goal = _vec(pose["position"])
    err = ""
    used = 0
    for attempt in range(retries + 1):
        try:
            if linear:
                ctx.tool("robot.go_to_pose_cartesian", pose=pose)
            else:
                ctx.tool("robot.go_to_pose", pose=pose, tolerance=tolerance, max_steps=max_steps)
            err = ""
            break
        except Exception as exc:  # stalled: look where the hand is
            err = str(exc)
            used = attempt + 1
            at = _vec(ctx.tool("robot.get_ee_pose")["pose"]["position"])
            if np.linalg.norm(at - goal) <= 0.5 * tol_m:
                break
    at = _vec(ctx.tool("robot.get_ee_pose")["pose"]["position"])
    miss = float(np.linalg.norm(at - goal))
    if miss > tol_m:
        raise PlanningFailed(f"hand stopped {miss * 1000:.0f} mm from {goal.round(3).tolist()} at "
                             f"{at.round(3).tolist()}: {err[:200]}")
    return {"reached": {"x": float(at[0]), "y": float(at[1]), "z": float(at[2])}, "miss_m": miss, "retries": used}
