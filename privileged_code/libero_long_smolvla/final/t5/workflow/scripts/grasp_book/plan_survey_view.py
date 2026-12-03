"""Second look at the book from a stand-off where the wrist camera sees all of it.

The survey frame is taken from the rest posture, where a book at the edge of
the camera's view is cut off and its footprint comes out short and turned.
This node keeps the hand's current rotation and height (the rest posture's
straight-down view) and moves it so the book's coarse centre sits
``offset_m`` from the hand in the table plane - the oblique view that sees the
book's top edge and one cover, all inside the image. Same idea as
``pointing-wrist-cameras`` (a chosen viewpoint, the image kept upright),
without its joint planner, which this connector does not offer.
"""

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    look_pose: dict[str, Any]
    coarse_center: dict[str, float]


def run(ctx: NodeContext, target_obb: dict[str, Any], offset_m: Any = (-0.10, -0.10)) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    c = target_obb["center"]
    look = {"position": {"x": float(c["x"]) + float(offset_m[0]), "y": float(c["y"]) + float(offset_m[1]),
                         "z": float(ee["position"]["z"])},
            "rotation": dict(ee["rotation"])}
    return {"look_pose": look, "coarse_center": {"x": float(c["x"]), "y": float(c["y"]), "z": float(c["z"])}}
