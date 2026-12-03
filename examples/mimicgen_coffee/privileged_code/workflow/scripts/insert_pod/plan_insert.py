"""Poses that carry the held pod over the holder and lower it into the cup.

All heights are measured, not assumed: the rim's height and centre come from
the scene cameras, the pod's height from its own depth blob, and where the
pod sits in the hand from the grasp (``pod_in_hand``). The hand is aimed so
the POD's axis, not the hand's, lands on the holder's axis.

- ``transit``: pod bottom ``transit_clear`` above the rim, hand over the holder.
- ``hover``: pod bottom ``hover_clear`` above the rim (fine alignment here).
- ``release``: pod bottom ``insert_depth`` below the rim - the tapered pod's
  narrow bottom is inside the cup while the fingertips (gripping high on the
  pod) are still above the rim.

The hand keeps the heading it grasped with (``grasp_pose`` rotation).
"""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    transit_pose: dict
    hover_pose: dict
    release_pose: dict
    target_xy: dict


def run(
    ctx: NodeContext,
    holder_center: dict,
    rim_z: float,
    pod_in_hand: dict,
    pod_height: float,
    grasp_pose: dict,
    transit_clear: float = 0.045,
    hover_clear: float = 0.015,
    insert_depth: float = 0.018,
) -> Output:
    x = float(holder_center["x"]) - float(pod_in_hand["x"])
    y = float(holder_center["y"]) - float(pod_in_hand["y"])
    # hand z for a given pod-bottom height: the pod's top sat pod_in_hand.z from the hand at the grasp
    def hand_z(bottom: float) -> float:
        return bottom + float(pod_height) - float(pod_in_hand["z"])

    def pose(z: float) -> dict:
        return {"position": {"x": x, "y": y, "z": z}, "rotation": dict(grasp_pose["rotation"])}

    rim = float(rim_z)
    return {
        "transit_pose": pose(hand_z(rim + transit_clear)),
        "hover_pose": pose(hand_z(rim + hover_clear)),
        "release_pose": pose(hand_z(rim - insert_depth)),
        "target_xy": {"x": x, "y": y, "z": hand_z(rim + hover_clear)},
    }
