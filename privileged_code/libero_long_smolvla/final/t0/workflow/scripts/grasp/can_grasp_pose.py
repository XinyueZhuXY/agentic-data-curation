"""Top-down grasp pose for an upright can.

The ``grasping-direct-ik`` grasp construction (the role of
``geometry.top_down_grasp_candidates`` + ``refine_top_down_grasp``, neither of
which this connector deploys) specialised to a cylinder: a can has no short
horizontal axis, so the jaw heading is free and is taken from
``heading_rotation`` - the hand's heading at the start of the episode, whose
jaws close across the table's y axis, so the hand's long body lies along y
over the can and clear of the objects in front of and behind it - or from
the hand's current heading when none is given; only the approach is squared
to straight down. Heights come from the perceived table
and can top:

* the commanded pose is the hand frame ``robot.get_ee_pose`` reports; its
  height is set relative to the can's perceived top: ``hand_above_top_m``
  above the top puts the palm just clear of the lid while the fingertips
  (~0.115 m below the hand frame) reach about two thirds down the can.

The canonical ``compute_align_pose`` then puts the pre-rotated hover above it.
"""

from typing import TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import OrientedBoundingBox, Se3Pose
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    grasp_pose: Se3Pose


def _down_rotation(rotation: dict) -> dict:
    """The straight-down rotation nearest ``rotation`` (same jaw heading)."""
    m = Rotation.from_quat([rotation["x"], rotation["y"], rotation["z"], rotation["w"]]).as_matrix()
    z = np.array([0.0, 0.0, -1.0])
    x = m[:, 0] - (m[:, 0] @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()
    return {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}


def run(
    ctx: NodeContext,
    target_obb: OrientedBoundingBox,
    table_z: float,
    hand_above_top_m: float = 0.08,
    heading_rotation: dict | None = None,
) -> Output:
    if heading_rotation is None:
        heading_rotation = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    rotation = _down_rotation(heading_rotation)
    c = target_obb["center"]
    top = float(c["z"]) + float(target_obb["extent"]["z"])
    grasp_z = top + hand_above_top_m
    grasp = {"position": {"x": float(c["x"]), "y": float(c["y"]), "z": grasp_z}, "rotation": rotation}
    return {"grasp_pose": grasp}
