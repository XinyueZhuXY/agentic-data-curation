"""Pitched handle grasp for a mug whose handle points away from where it must go.

The handle loop stands in the vertical plane through the mug axis, so the
jaws close ACROSS it (closing axis horizontal, perpendicular to the handle
direction) and the approach is tilted from straight down toward the mug body
by ``pitch_deg``. The tilt keeps the hand behind and above the handle, which
is what later lets the mug go deep under a low ceiling (a cavity) while the
hand stays outside. For a tilted grasp the closing-axis sign is the one that
keeps the wrist housing above the hand. The jaw travel axis is the hand's
local x, measured from the home pose's wrist image (both fingertips sit at
the left and right image borders, i.e. along local x).

Returns hand (ee) poses for ``robot.go_to_pose`` - the tool-centre point is
``tcp_offset_m`` ahead of the hand along its approach axis - plus the TCP
points they correspond to.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    grasp_pose: dict
    align_pose: dict
    grasp_tcp: dict
    approach: dict
    close_axis: dict
    tcp_offset_m: float
    pitch_deg: float


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _v3(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _quat(m: np.ndarray) -> dict[str, float]:
    x, y, z, w = Rotation.from_matrix(m).as_quat()
    return {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}


def run(
    ctx: NodeContext,
    handle_point: dict,
    handle_dir: dict,
    table_z: float,
    pitch_deg: float = 60.0,
    grasp_height: float = 0.055,
    inset_m: float = 0.0,
    standoff_m: float = 0.09,
    vertical_standoff: bool = True,
    tcp_offset_m: float = 0.107,
) -> Output:
    u = _vec(handle_dir)
    u[2] = 0.0
    u /= np.linalg.norm(u)
    phi = np.radians(pitch_deg)
    a = np.array([-u[0] * np.sin(phi), -u[1] * np.sin(phi), -np.cos(phi)])   # toward the body, downward
    t = np.array([-u[1], u[0], 0.0])                                           # across the handle
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    q = ee["rotation"]
    cur = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    # The jaws of this hand travel along its local x axis (the fingers of the
    # home pose spread along world y, which is the home pose's local x), so
    # the closing axis is written into column 0.
    # Of the two closing-axis signs, take the one that puts the wrist housing
    # (offset along the hand's -y) above the hand rather than below and behind
    # it, where it would sweep the low obstacles beside the carry path; for a
    # straight-down grasp, where both are level, keep the live wrist's sign.
    if abs(pitch_deg) > 1.0:
        if np.cross(a, t)[2] > 0:
            t = -t
    elif cur[:, 0] @ t < 0:
        t = -t
    rot = np.column_stack([t, np.cross(a, t), a])
    tcp = _vec(handle_point)
    tcp = tcp - u * inset_m
    tcp[2] = float(table_z) + grasp_height
    hand = tcp - tcp_offset_m * a
    # The hover sits straight above the grasp (not back along the tilted
    # approach, which would put the hand further out of reach); the jaws
    # straddle the handle across its width, so a vertical descent is clear.
    back = np.array([0.0, 0.0, -1.0]) if vertical_standoff else a
    align_hand = hand - standoff_m * back
    rq = _quat(rot)
    return {
        "grasp_pose": {"position": _v3(hand), "rotation": rq},
        "align_pose": {"position": _v3(align_hand), "rotation": rq},
        "grasp_tcp": _v3(tcp),
        "approach": _v3(a),
        "close_axis": _v3(t),
        "tcp_offset_m": tcp_offset_m,
        "pitch_deg": pitch_deg,
    }
