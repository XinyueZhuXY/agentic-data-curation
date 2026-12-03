"""Release into the basket: open, let the can settle, retract straight up.

``transporting-objects``' canonical ``place_release`` with the open settle
exposed (``settle_steps``; the canonical 60 steps is an eighth of this task's
horizon) and an optional partial opening (``open_fraction``): the gripper opens with a short settle so the can lands before the hand moves, then a straight-up line to
``hover_z`` (``place_position.z + rise_m`` when left at -1) keeping the wrist
rotation the transport arrived with.
"""

from typing import TypedDict

from gap import NodeContext
from gap_core.types import Vec3


class Output(TypedDict):
    done: bool


def run(ctx: NodeContext, place_position: Vec3, settle_steps: int = 15, rise_m: float = 0.10,
        hover_z: float = -1.0, open_fraction: float = 1.0) -> Output:
    if open_fraction < 1.0:
        # Open only as far as the release needs: the fingers stay clear of the walls.
        ctx.tool("robot.set_grip", fraction=float(open_fraction), settle_steps=int(settle_steps))
    else:
        ctx.tool("robot.open_gripper", settle_steps=int(settle_steps))
    if hover_z < 0.0:
        hover_z = float(place_position["z"]) + rise_m
    rotation = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    ctx.tool("robot.go_to_pose_cartesian", pose={
        "position": {"x": float(place_position["x"]), "y": float(place_position["y"]), "z": float(hover_z)},
        "rotation": rotation})
    return {"done": True}
