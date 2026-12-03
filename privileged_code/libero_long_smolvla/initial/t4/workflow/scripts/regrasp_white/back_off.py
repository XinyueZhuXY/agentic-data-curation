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
    ctx.tool("robot.open_gripper", settle_steps=10)
    here = ctx.tool("robot.get_ee_pose")["pose"]
    p = dict(here["position"])
    target = {"position": {"x": float(p["x"]) - back_m, "y": float(p["y"]),
                           "z": max(float(p["z"]) + up_m, min_z)},
              "rotation": dict(here["rotation"])}
    ctx.tool("robot.go_to_pose_cartesian", pose=target)
    return {"pose": ctx.tool("robot.get_ee_pose")["pose"]}
