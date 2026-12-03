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
    _grip_until_still(ctx, False, int(settle_steps))
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    p = pose["position"]
    try:
        ctx.tool("robot.go_to_pose_cartesian",
                 pose={"position": {"x": p["x"], "y": p["y"], "z": float(p["z"]) + retract_m},
                       "rotation": pose["rotation"]})
    except Exception:  # noqa: BLE001
        pass
    return {"done": True}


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
