"""Lift the hand straight up out of the scene camera's way before a re-look.

After a missed grasp the hand is down at the object; the agentview camera looks
from the front and above, so a hand standing ``lift_m`` higher (and at least
``min_z``, which puts the fingertips above the perception height band) over
the same spot no longer hides the object or merges with it.
"""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    z: float


def run(ctx: NodeContext, lift_m: float = 0.12, min_z: float = 0.42) -> Output:
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    p = pose["position"]
    z = max(float(p["z"]) + lift_m, min_z)
    try:
        ctx.tool("robot.go_to_pose_cartesian",
                 pose={"position": {"x": p["x"], "y": p["y"], "z": z}, "rotation": pose["rotation"]})
    except Exception:  # noqa: BLE001
        pass
    return {"z": float(ctx.tool("robot.get_ee_pose")["pose"]["position"]["z"])}
