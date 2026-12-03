"""Top-down rim grasp for a bowl: the jaws straddle the bowl wall on the side facing the arm.

Adapted from grasping-direct-ik's refine_top_down_grasp + compute_align_pose for a
round open container, which has no short horizontal axis to close across: the
grasp point is the rim point on the line from the bowl's centre directly away
from ``away_from`` (the arm's base, so the hand's long body stays over the bowl and
the clear table beyond it rather than over whatever stands between the arm and the
bowl), set ``wall_inset_m`` inside the measured outer rim radius (the middle of the
wall), and the jaws close along that radial line, so one finger enters the bowl
and the other stays outside it. The pads' centre is put ``pad_below_rim_m`` under
the measured rim height, so the pads cover the top of the wall while the inner
fingertip stays clear of the bowl's floor.

Poses are for the hand frame ``robot.get_ee_pose`` reports and ``robot.go_to_pose``
drives; ``hand_to_pad_m`` is the hand-to-pad-centre distance along the approach.
``heading_deg`` is passed to ``robot.grasp_frame``; on this arm the jaws close along
heading + 90 deg (measured from the wrist camera: heading -90 closes along world x)
and heading -90 keeps the last wrist joint mid-range, so the graph pins it.

Returns ``grasp_pose`` and the pre-rotated hover ``align_pose`` straight above it.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    grasp_pose: Se3Pose
    align_pose: Se3Pose
    grasp_point: dict[str, float]


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def run(
    ctx: NodeContext,
    bowl_center: Any,
    bowl_rim_z: float,
    bowl_radius: float,
    away_from: Any = (0.0, 0.0, 0.0),
    heading_deg: float = -90.0,
    wall_inset_m: float = 0.005,
    pad_below_rim_m: float = 0.007,
    hand_to_pad_m: float = 0.103,
    clearance_m: float = 0.10,
) -> Output:
    c = _vec(bowl_center)
    u = c[:2] - _vec(away_from)[:2]
    u = u / max(np.linalg.norm(u), 1e-9)
    p = c[:2] + u * (float(bowl_radius) - wall_inset_m)
    rot = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0}, close_heading_deg=heading_deg)["rotation"]
    z = float(bowl_rim_z) - pad_below_rim_m + hand_to_pad_m
    grasp: Se3Pose = {"position": {"x": float(p[0]), "y": float(p[1]), "z": z}, "rotation": dict(rot)}
    align: Se3Pose = {"position": {"x": float(p[0]), "y": float(p[1]), "z": z + clearance_m}, "rotation": dict(rot)}
    return {"grasp_pose": grasp, "align_pose": align,
            "grasp_point": {"x": float(p[0]), "y": float(p[1]), "z": float(bowl_rim_z) - pad_below_rim_m}}
