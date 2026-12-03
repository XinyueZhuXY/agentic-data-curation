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
        _grip_until_still(ctx, False, int(settle_steps))
    if hover_z < 0.0:
        hover_z = float(place_position["z"]) + rise_m
    rotation = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    ctx.tool("robot.go_to_pose_cartesian", pose={
        "position": {"x": float(place_position["x"]), "y": float(place_position["y"]), "z": float(hover_z)},
        "rotation": rotation})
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
