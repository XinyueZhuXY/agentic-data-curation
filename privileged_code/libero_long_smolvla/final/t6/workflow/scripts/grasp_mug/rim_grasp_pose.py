"""Top-down rim grasp for a mug too wide for the jaws.

grasping-direct-ik's align-then-descend contract, with the grasp point moved
from the OBB centre (a 9 cm mug does not fit an 8 cm jaw) to the cup wall at
``centre + (radius - wall_inset) * side``, ``side`` being the horizontal
direction ``side_deg`` from the mug centre (0 deg = the wall farthest from the
robot, clear of the handle).

``mode`` picks how the jaws meet the wall:

- ``chord`` (default): the jaws close along the wall's tangent, both fingers
  outside the cup, and pinch the chord of wall material that crosses the line
  between them (about 4 cm of wall at a 4 mm inset). It tolerates a radial
  error of several centimetres inward and needs no wrist turn from the
  resting top-down posture.
- ``radial``: the jaws close along the radius, one finger inside the cup.

The jaw heading is composed by ``robot.grasp_frame``. On this hand the jaws
close ``close_axis_yaw_offset_deg`` (90 deg, measured: asked for heading 0 the
fingers spread along world y in both cameras) from the heading asked for, so
the request is corrected by that offset. Of the two equivalent requests (h,
h + 180) the one nearer the live wrist rotation is used so the wrist never
unspools half a turn.

Poses are stated for the end-effector the connector reports and servoes
(the hand), ``hand_to_tcp`` above the point between the pads; the depths
are for the pads. Returns the grasp pose, the hover pose straight above it
(pads ``hover_above_rim`` above the rim), and the offset of the grasp point
from the mug centre, which the place step needs to put the mug -- not the
grasp point -- on the plate.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import OrientedBoundingBox, Se3Pose, Vec3
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    grasp_pose: Se3Pose
    align_pose: Se3Pose
    grasp_offset: Vec3
    rim_z: float


def _rot(q: dict[str, Any]) -> Rotation:
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])


def run(
    ctx: NodeContext,
    mug_obb: OrientedBoundingBox,
    side_deg: float = 180.0,
    wall_inset: float = 0.004,
    depth_below_rim: float = 0.03,
    hover_above_rim: float = 0.06,
    hand_to_tcp: float = 0.115,
    mode: str = "chord",
    close_axis_yaw_offset_deg: float = 90.0,
) -> Output:
    c = mug_obb["center"]
    radius = float(mug_obb["extent"]["x"])
    rim_z = float(c["z"]) + float(mug_obb["extent"]["z"])
    side = np.radians(side_deg)
    d = np.array([np.cos(side), np.sin(side)])
    gx, gy = np.array([c["x"], c["y"]]) + (radius - wall_inset) * d

    current = _rot(ctx.tool("robot.get_ee_pose")["pose"]["rotation"])
    best, best_ang = None, 1e9
    close_heading = side_deg + (90.0 if mode == "chord" else 0.0)
    request = close_heading - close_axis_yaw_offset_deg
    for heading in (request, request + 180.0):
        rot = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0},
                       close_heading_deg=float(((heading + 180.0) % 360.0) - 180.0))["rotation"]
        ang = float((_rot(rot) * current.inv()).magnitude())
        if ang < best_ang:
            best, best_ang = dict(rot), ang

    # Poses are commanded for the reported end-effector (the hand), which sits
    # ``hand_to_tcp`` above the point between the pads along the approach.
    grasp: Se3Pose = {"position": {"x": float(gx), "y": float(gy),
                                   "z": rim_z - depth_below_rim + hand_to_tcp}, "rotation": best}
    align: Se3Pose = {"position": {"x": float(gx), "y": float(gy),
                                   "z": rim_z + hover_above_rim + hand_to_tcp}, "rotation": best}
    return {"grasp_pose": grasp, "align_pose": align,
            "grasp_offset": {"x": float(gx - c["x"]), "y": float(gy - c["y"]), "z": 0.0},
            "rim_z": rim_z}
