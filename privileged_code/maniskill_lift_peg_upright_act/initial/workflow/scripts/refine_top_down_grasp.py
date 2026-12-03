"""Top-down grasp near the peg's far end, closing across its width.

Specialised from grasping-direct-ik's refine_top_down_grasp + compute_align_pose.
The fingertips go down to tip_z_m above the table (the hand pose is commanded
tip_drop_m higher, as measured from depth). The grasp point is grip_in_m in from the measured far end (the end facing the
camera, never hidden by the hand), on the peg's centre line - further in when
that point lies beyond max_reach_m from the base; the jaws close
across the peg's short horizontal axis: the hand turns about the vertical by the
smallest angle that brings its closing axis, measured from depth (measure_hand),
across the peg. The hover pose shares the grasp rotation, so the
descent is a straight orientation-locked line.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict[str, Any]
    grip_in_m: float
    align_pose: dict[str, Any]
    close_heading_deg: float
    turn_deg: float


def _rot(q: dict[str, float]) -> np.ndarray:
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()


def _q(m: np.ndarray) -> dict[str, float]:
    x, y, z, w = Rotation.from_matrix(m).as_quat()
    return {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}


def run(
    ctx: NodeContext,
    far_end: dict[str, float],
    peg_axis: dict[str, float],
    close_axis: dict[str, float],
    width_m: float = 0.05,
    tip_drop_m: float = 0.113,
    grip_in_m: float = 0.03,
    tip_z_m: float = 0.006,
    hover_m: float = 0.05,
    width_range_m: Any = (0.03, 0.08),
    max_reach_m: float = 0.76,
) -> Output:
    if not (width_range_m[0] <= width_m <= width_range_m[1]):
        raise RuntimeError(f"peg width {width_m * 1000:.0f} mm outside {width_range_m}")
    axis = np.array([peg_axis["x"], peg_axis["y"], 0.0])
    axis /= np.linalg.norm(axis)
    short_axis = np.array([-axis[1], axis[0], 0.0])
    far = np.array([far_end["x"], far_end["y"]])
    # a hand pointing straight down cannot reach the table much beyond max_reach_m from the base:
    # grip further in along the peg rather than stall short of the grasp
    over = float(np.linalg.norm(far - grip_in_m * axis[:2]) - max_reach_m)
    if over > 0:
        grip_in_m += over / max(float(axis[:2] @ (far / np.linalg.norm(far))), 0.3)
    gxy = far - grip_in_m * axis[:2]

    # turn the hand about the vertical by the smallest angle that lays its measured closing axis across the peg
    cur = _rot(ctx.tool("robot.get_ee_pose")["pose"]["rotation"])
    ca = np.array([close_axis["x"], close_axis["y"]])
    turn = float(np.degrees(np.arctan2(ca[0] * short_axis[1] - ca[1] * short_axis[0], ca @ short_axis[:2])))
    turn = (turn + 90.0) % 180.0 - 90.0
    r = Rotation.from_euler("z", turn, degrees=True).as_matrix() @ cur
    heading = float(np.degrees(np.arctan2(short_axis[1], short_axis[0])))
    q = _q(r)
    hand_z = tip_z_m + tip_drop_m                 # the reported hand pose sits tip_drop_m above the fingertips
    grasp = {"position": {"x": float(gxy[0]), "y": float(gxy[1]), "z": float(hand_z)}, "rotation": q}
    align = {"position": {"x": float(gxy[0]), "y": float(gxy[1]), "z": float(hand_z + hover_m)}, "rotation": dict(q)}
    log.info("grasp", extra={"data": {"grasp": [float(gxy[0]), float(gxy[1]), hand_z], "grip_in": grip_in_m, "heading": heading,
                                      "turn_deg": turn}})
    return {"grasp_pose": grasp, "grip_in_m": float(grip_in_m), "align_pose": align, "close_heading_deg": float(heading), "turn_deg": float(turn)}
