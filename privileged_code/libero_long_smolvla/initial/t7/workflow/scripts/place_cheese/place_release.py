"""Open over the container, let the object fall in, retract straight up.

place_release with a shorter, parameterised settle: the jaws open, the hand
holds for ``settle_steps`` so the object leaves the pads, then a straight
``retract_m`` lift keeps the open fingers off the object and the rim.
"""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    done: bool


def run(ctx: NodeContext, settle_steps: int = 15, retract_m: float = 0.06) -> Output:
    ctx.tool("robot.open_gripper", settle_steps=int(settle_steps))
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    p = pose["position"]
    try:
        ctx.tool("robot.go_to_pose_cartesian",
                 pose={"position": {"x": p["x"], "y": p["y"], "z": float(p["z"]) + retract_m},
                       "rotation": pose["rotation"]})
    except Exception:  # noqa: BLE001
        pass
    return {"done": True}
