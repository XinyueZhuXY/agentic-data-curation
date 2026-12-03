"""Open the jaws to let the bowl settle on the drawer floor, then retreat straight up.

Adapted from transporting-objects' ``place_release``: the jaws open only to
``open_fraction`` (enough to free the rim without the outer jaw sweeping into the
drawer's side wall), settle so the bowl lands, and the hand rises along a
straight line with the grasp-time wrist rotation.
"""

from typing import Any, TypedDict

from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    retreat_z: float


def run(
    ctx: NodeContext,
    place_position: Any,
    heading_deg: float = -90.0,
    open_fraction: float = 0.7,
    settle_steps: int = 15,
    retreat_z: float = 0.25,
) -> Output:
    ctx.tool("robot.set_grip", fraction=open_fraction, settle_steps=settle_steps)
    rot = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0}, close_heading_deg=heading_deg)["rotation"]
    pose: Se3Pose = {"position": {"x": float(place_position["x"]), "y": float(place_position["y"]), "z": retreat_z},
                     "rotation": rot}
    ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    return {"retreat_z": retreat_z}
