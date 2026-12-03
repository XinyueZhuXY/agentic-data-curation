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
    ctx.tool("robot.open_gripper", settle_steps=int(settle_steps))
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
