"""Top-down grasp of an upright book across its thickness, from its perceived box.

Specialises ``grasping-direct-ik``'s refine step for a thin object standing on
edge. ``target_obb`` is ``perceiving-objects-by-height``'s box (axes: long
side of the footprint, short side, surface normal; base on the table): the
jaws close across the short horizontal axis - the book's thickness - and the
pads go ``grip_depth_m`` below its top edge. The returned ``grasp_pose`` feeds
``compute_align_pose`` (the pre-rotated hover) and the straight descent, so the
hover and the grasp share one rotation.

The wrist rotation is composed by ``robot.grasp_frame``. On this connector the
jaws physically close ``close_axis_offset_deg`` away from the heading
``grasp_frame`` is asked for (measured on the live hand), so the request is
corrected by it. Of the two equivalent headings (a parallel jaw is symmetric
under a half turn) the one nearest ``ref_heading_deg`` - the rest posture's,
where the last wrist joint sits mid-range - is used.

``pad_drop_m`` is the distance along the approach from the commanded hand pose
to the pad centres on this arm. With a ``reference`` centre (the survey's), a
box more than ``agree_m`` away from it routes ``disagree`` - one of the two
looks found something else - instead of grasping.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    grasp_pose: dict[str, Any]
    heading_deg: float
    thickness_heading_deg: float
    top_z: float
    table_z: float
    height_m: float
    hang_m: float
    shift_m: float


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def run(
    ctx: NodeContext,
    target_obb: dict[str, Any],
    grip_depth_m: float = 0.025,
    pad_drop_m: float = 0.107,
    reference: dict[str, float] | None = None,
    agree_m: float = 0.04,
    close_axis_offset_deg: float = 90.0,
    ref_heading_deg: float = 180.0,
) -> Output:
    q = target_obb["orientation"]
    axes = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    ext = np.array([target_obb["extent"][k] for k in ("x", "y", "z")], dtype=np.float64)
    vertical = int(np.argmax(np.abs(axes[2, :])))
    horizontal = [i for i in range(3) if i != vertical]
    short = min(horizontal, key=lambda i: ext[i])
    thick = axes[:, short]
    thickness_heading = float(np.degrees(np.arctan2(thick[1], thick[0])))
    cands = [thickness_heading + close_axis_offset_deg, thickness_heading + close_axis_offset_deg + 180.0]
    heading = min(cands, key=lambda h: abs(_wrap(h - ref_heading_deg))) % 360.0
    rotation = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0},
                        close_heading_deg=heading)["rotation"]
    c = target_obb["center"]
    half_h = float(ext[vertical])
    top_z = float(c["z"]) + half_h
    table_z = float(c["z"]) - half_h
    height = 2.0 * half_h

    def pose(z: float) -> dict[str, Any]:
        return {"position": {"x": float(c["x"]), "y": float(c["y"]), "z": float(z)}, "rotation": dict(rotation)}

    shift = 0.0 if reference is None else float(np.hypot(float(c["x"]) - float(reference["x"]),
                                                         float(c["y"]) - float(reference["y"])))
    return {"route": "found" if shift <= agree_m else "disagree", "grasp_pose": pose(top_z - grip_depth_m + pad_drop_m),
            "heading_deg": float(heading), "thickness_heading_deg": thickness_heading % 180.0, "top_z": top_z,
            "table_z": table_z, "height_m": height, "hang_m": height - grip_depth_m, "shift_m": shift}
