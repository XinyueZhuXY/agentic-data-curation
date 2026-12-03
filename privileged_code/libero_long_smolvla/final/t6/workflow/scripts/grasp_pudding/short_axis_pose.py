"""Top-down short-axis grasp of a box lying on the table.

grasping-direct-ik's refine + compute_align in one deterministic step (the
grasping-short-axis rule): the jaws close across the OBB's shorter horizontal
axis, composed by ``robot.grasp_frame``, choosing between the two equivalent
headings the one nearer the live wrist rotation. The TCP goes to the OBB's XY
centre at ``grasp_height_frac`` of the box height above its base (never lower
than ``min_tcp_above_base`` so the fingertips stay off the table); the hover
pose puts the pads ``hover_above_top`` above the box top with the same
rotation. Poses are stated for the end-effector the connector reports (the
hand), ``hand_to_tcp`` above the point between the pads. On this hand the jaws
close ``close_axis_yaw_offset_deg`` (90 deg, measured from the cameras) from
the heading ``robot.grasp_frame`` is asked for, so the request carries that
correction.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import OrientedBoundingBox, Se3Pose
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    grasp_pose: Se3Pose
    align_pose: Se3Pose
    close_heading_deg: float


def _rot(q: dict[str, Any]) -> Rotation:
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])


def run(
    ctx: NodeContext,
    target_obb: OrientedBoundingBox,
    grasp_height_frac: float = 0.5,
    min_tcp_above_base: float = 0.018,
    hover_above_top: float = 0.06,
    hand_to_tcp: float = 0.115,
    close_axis_yaw_offset_deg: float = 90.0,
) -> Output:
    c = target_obb["center"]
    ext = np.array([target_obb["extent"][k] for k in ("x", "y", "z")], dtype=float)
    r = _rot(target_obb["orientation"]).as_matrix()
    vertical = int(np.argmax(np.abs(r.T @ np.array([0.0, 0.0, 1.0]))))
    horizontal = [i for i in range(3) if i != vertical]
    short = min(horizontal, key=lambda i: ext[i])
    axis = r[:, short]
    heading = float(np.degrees(np.arctan2(axis[1], axis[0])))
    base = float(c["z"]) - ext[vertical]
    top = float(c["z"]) + ext[vertical]
    tcp_z = max(base + grasp_height_frac * (top - base), base + min_tcp_above_base)
    # Commanded poses are for the reported end-effector (the hand), which sits
    # ``hand_to_tcp`` above the point between the pads.
    tcp_z += hand_to_tcp

    current = _rot(ctx.tool("robot.get_ee_pose")["pose"]["rotation"])
    best, best_ang, best_h = None, 1e9, heading
    request = heading - close_axis_yaw_offset_deg
    for h in (request, request + 180.0):
        h = ((h + 180.0) % 360.0) - 180.0
        rot = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0},
                       close_heading_deg=float(h))["rotation"]
        ang = float((_rot(rot) * current.inv()).magnitude())
        if ang < best_ang:
            best, best_ang, best_h = dict(rot), ang, h

    grasp: Se3Pose = {"position": {"x": float(c["x"]), "y": float(c["y"]), "z": tcp_z}, "rotation": best}
    align: Se3Pose = {"position": {"x": float(c["x"]), "y": float(c["y"]), "z": top + hover_above_top + hand_to_tcp},
                      "rotation": best}
    return {"grasp_pose": grasp, "align_pose": align, "close_heading_deg": best_h}
