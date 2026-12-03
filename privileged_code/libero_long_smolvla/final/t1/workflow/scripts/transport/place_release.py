"""Release into a container: open the gripper, then a LINEAR retract straight up.

Opens with a settle so the object lands inside the container, then retracts
vertically with ``robot.go_to_pose_cartesian``. The hover height is derived
from the placement pose (``hover_z`` left at its ``-1.0`` sentinel -> 10 cm
above it) and the retract keeps whichever downward wrist rotation the
transport arrived with. ``settle_steps`` is exposed (the bundle's copy holds
60) because the jaws are clear of a flat box within a few steps and the
episode has a fixed horizon.
"""

from typing import TypedDict

from gap import NodeContext
from gap_core.types import Vec3


class Output(TypedDict):
    done: bool


def run(ctx: NodeContext, place_position: Vec3, hover_z: float = -1.0, settle_steps: int = 60) -> Output:
    _grip_until_still(ctx, False, int(settle_steps))
    p = place_position
    if hover_z < 0.0:
        hover_z = float(p["z"]) + 0.10
    current_rotation = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    ctx.tool(
        "robot.go_to_pose_cartesian",
        pose={
            "position": {"x": float(p["x"]), "y": float(p["y"]), "z": float(hover_z)},
            "rotation": current_rotation,
        },
    )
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
