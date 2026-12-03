"""Where the hand must be for the held pot to stand on its slot.

The knob is on the pot's axis, so the hand goes over the slot centre, corrected
by the small hand-to-knob offset left at the grasp.
"""

from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    drop_x: float
    drop_y: float
    safe_height: float


def run(ctx: NodeContext, slot: dict[str, float], ee_pose_at_grasp: dict[str, Any], knob: dict[str, float],
        lift_m: float = 0.23) -> Output:
    g = ee_pose_at_grasp["position"]
    return {"drop_x": float(slot["x"]) + float(g["x"]) - float(knob["x"]),
            "drop_y": float(slot["y"]) + float(g["y"]) - float(knob["y"]),
            "safe_height": float(g["z"]) + lift_m}
