"""Lift the hand clear of the table before the scene camera looks.

A hand left low beside the items (after a missed grasp) stands in the height
band the item search uses and can merge with an item's blob. Raised straight
up above ``min_z`` it is far above the band and, being above rather than in
front of what it hovers over, hides nothing from the scene camera.
"""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    moved: bool


def run(ctx: NodeContext, min_z: float = 0.30, lift_to_z: float = 0.33) -> Output:
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    if float(pose["position"]["z"]) >= min_z:
        return {"moved": False}
    p = pose["position"]
    ctx.tool("robot.go_to_pose_cartesian",
             pose={"position": {"x": float(p["x"]), "y": float(p["y"]), "z": float(lift_to_z)},
                   "rotation": pose["rotation"]})
    return {"moved": True}
