"""Release into a container: open the gripper, then a LINEAR retract straight up.

Opens with a settle so the object lands inside the container, then retracts
vertically with ``robot.go_to_pose_cartesian`` (cuRobo ``plan_directed_linear``)
instead of a free-space ``robot.go_home`` swing. Leaving the arm at hover above
the container is fine for a loop: the next grasp's rise/XY segments carry it to
the next object, and an overhead camera sees the table clearly.

The hover height is derived from the placement pose (``hover_z`` left at its
``-1.0`` sentinel → 10 cm above it) rather than being a resting literal for one
workspace, and the retract keeps whichever downward wrist rotation the
transport arrived with (``robot.get_ee_pose``) instead of forcing a canonical
one — a vertical retract that also turns the wrist can fail after the object
has already been released.
"""

from typing import TypedDict

from gap import NodeContext
from gap_core.types import Vec3


class Output(TypedDict):
    done: bool


def run(ctx: NodeContext, place_position: Vec3, hover_z: float = -1.0) -> Output:
    # Open + hold so the released object settles in the container BEFORE retracting.
    _grip_until_still(ctx, False, 60)
    p = place_position
    # Derive the retract height from the placement pose unless pinned.
    if hover_z < 0.0:
        hover_z = float(p["z"]) + 0.10
    # Preserve whichever downward yaw the transport selected as reachable.
    # Forcing a canonical yaw here turns a vertical retract into an unnecessary
    # wrist rotation and can fail after the object has already been released.
    current_rotation = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    # Straight-up retract to hover (Z only).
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
