"""Before a second attempt: open the jaws and take the hand up and back, out of the scene camera's view.

The scene camera looks at the table from the far side (+x), so a hand that is above or in
front of a mug hides its rim; up to ``min_z`` and ``back_m`` toward the robot clears it.
The rotation is kept (a straight Cartesian move).
"""

from typing import TypedDict

from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    pose: Se3Pose


def run(ctx: NodeContext, back_m: float = 0.08, up_m: float = 0.08, min_z: float = 0.30) -> Output:
    _grip_until_still(ctx, False, 10)
    here = ctx.tool("robot.get_ee_pose")["pose"]
    p = dict(here["position"])
    target = {"position": {"x": float(p["x"]) - back_m, "y": float(p["y"]),
                           "z": max(float(p["z"]) + up_m, min_z)},
              "rotation": dict(here["rotation"])}
    ctx.tool("robot.go_to_pose_cartesian", pose=target)
    return {"pose": ctx.tool("robot.get_ee_pose")["pose"]}


def _grip_until_still(ctx, close, max_steps, tol_m=0.0004, min_steps=2):
    """v1: command the gripper until the fingers stop moving (capped at the old fixed hold)."""
    tool = "robot.close_gripper" if close else "robot.open_gripper"
    def gap():
        try:
            p = ctx.tool("robot.get_observation")["arms"][0].get("proprio_state")
            return float(p[-2]) - float(p[-1])
        except Exception:  # noqa: BLE001
            return None
    prev = gap()
    for n in range(1, int(max_steps) + 1):
        ctx.tool(tool, settle_steps=1)
        g = gap()
        if n >= min_steps and g is not None and prev is not None and abs(g - prev) < tol_m:
            break
        prev = g
