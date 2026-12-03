"""Compute where the hand must put the held bowl inside the open drawer (no motion).

Adapted from transporting-objects' ``transport_descend_linear`` for a drawer whose
opening is bounded by the front panel on one side and the cabinet face (the
overhang the drawer slides under) on the other. The bowl's centre is placed on
the drawer's centre line, midway between the inside of the front panel and the
cabinet face along the drawer's travel, shifted ``lateral_shift_m`` toward the
side away from the arm's jaws; the hand target follows from where the hand held the
bowl relative to the bowl's measured centre at the grasp (``ee_pose_at_grasp``).
The descent ends with the bowl's base ``release_gap_m`` above the measured drawer
floor: the hand-to-base distance is the grasp-time hand height above the support
the bowl stood on.

The returned ``place_pose`` keeps the grasp-time wrist rotation (``robot.grasp_frame``
at the grasp heading); transporting-objects' ``waypoint_move`` carries the bowl over
it at a safe height and a straight descent ends there.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    place_pose: Se3Pose
    bowl_target: dict[str, float]
    margins_m: dict[str, float]


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def run(
    ctx: NodeContext,
    bowl_center: Any,
    bowl_radius: float,
    ee_pose_at_grasp: Any,
    support_z: float,
    front_point: Any,
    face_point: Any,
    facing: Any,
    floor_z: float,
    heading_deg: float = -90.0,
    inner_wall_m: float = 0.013,
    lateral_shift_m: float = 0.012,
    release_gap_m: float = 0.022,
) -> Output:
    rot = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0}, close_heading_deg=heading_deg)["rotation"]
    hand_g = _vec(ee_pose_at_grasp["position"])
    c = _vec(bowl_center)
    offset = c[:2] - hand_g[:2]                         # bowl centre relative to the hand, in the plane
    f = _vec(facing)
    f[2] = 0.0
    f /= np.linalg.norm(f)
    lat = np.array([-f[1], f[0], 0.0])
    front, face = _vec(front_point), _vec(face_point)
    inner = (front - face) @ f - inner_wall_m           # usable depth from the face to the inside of the front panel
    along = 0.5 * inner                                 # bowl centre midway, measured out from the face
    # shift away from the hand so the outer jaw stays clear of the side wall when it opens
    side = np.sign(offset @ lat[:2]) or 1.0
    target_xy = face[:2] + along * f[:2] + side * lateral_shift_m * lat[:2]
    margins = {"to_face": float(along - bowl_radius), "to_front_wall": float(inner - along - bowl_radius)}
    hand_xy = target_xy - offset
    hand_above_base = hand_g[2] - float(support_z)
    place_z = float(floor_z) + hand_above_base + release_gap_m

    pose: Se3Pose = {"position": {"x": float(hand_xy[0]), "y": float(hand_xy[1]), "z": float(place_z)},
                     "rotation": dict(rot)}
    return {"place_pose": pose,
            "bowl_target": {"x": float(target_xy[0]), "y": float(target_xy[1]), "z": float(floor_z)},
            "margins_m": margins}
