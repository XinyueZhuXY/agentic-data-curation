"""Build both grasps from the parts' measured axes (picking-objects-by-axis, two hands at once).

Each part is approached from BEHIND along its own long axis - from the end
facing away from the other part - pitched down by ``pitch_deg``, jaws closing
across its width, so its working end (the peg's tip, the socket's mouth)
points out past the fingertips toward the other part. The grasp point sits
``grasp_from_rear_m`` in from the rear end, at a TCP height that keeps the
fingertips (``finger_reach_m`` past the TCP along the approach, plus the
finger's half thickness) above the table. The hand frame follows the
connector contract (TCP +x = approach, +y = closing axis); the closing axis is
``up x u`` so the hand's top (TCP +z, where the wrist camera sits) stays up.

Outputs, per role: the grasp and stand-off poses, the lift pose, and the
part's centre/axis/ends in the TCP frame at the grasp (the in-hand prior the
present/align steps start from).
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    peg_plan: dict[str, Any]
    socket_plan: dict[str, Any]
    evidence: str


def _pose(p: np.ndarray, r: np.ndarray) -> dict[str, Any]:
    x, y, z, w = Rotation.from_matrix(r).as_quat()
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def _plan_part(part: dict[str, Any], other: dict[str, Any], arm: int, table_z: float, up: np.ndarray,
               pitch_deg: float, grasp_from_rear_m: float, tcp_height_m: float, standoff_m: float,
               lift_m: float, finger_reach_m: float, finger_half_thick_m: float, floor_clearance_m: float
               ) -> dict[str, Any]:
    c = np.asarray(part["center"], dtype=np.float64)
    axis = np.asarray(part["axis"], dtype=np.float64)
    axis -= (axis @ up) * up
    axis /= np.linalg.norm(axis)
    toward = np.asarray(other["center"], dtype=np.float64) - c
    u = axis if toward @ axis >= 0 else -axis           # points from this part's rear to its working end
    half = 0.5 * float(part["length_m"])
    th = np.radians(pitch_deg)
    a = np.cos(th) * u - np.sin(th) * up                 # approach (TCP +x)
    close = np.cross(up, u)
    close /= np.linalg.norm(close)                       # closing axis (TCP +y), horizontal
    z_axis = np.cross(a, close)                          # TCP +z (hand top), points up
    rot = np.column_stack([a, close, z_axis])
    grasp_xy = c - u * (half - grasp_from_rear_m)
    # lowest fingertip point: reach along the approach plus the finger's half thickness below it
    floor = table_z + finger_reach_m * np.sin(th) + finger_half_thick_m * np.cos(th) + floor_clearance_m
    z = max(table_z + tcp_height_m, floor)
    grasp = grasp_xy.copy()
    grasp = grasp - (grasp @ up) * up + z * up
    standoff = grasp - standoff_m * a + 0.02 * up
    lifted = grasp + lift_m * up
    rear = c - u * half
    tip = c + u * half
    in_tcp = lambda p: [float(v) for v in rot.T @ (np.asarray(p) - grasp)]
    return {
        "arm_id": int(arm),
        "grasp_pose": _pose(grasp, rot),
        "standoff_pose": _pose(standoff, rot),
        "lift_pose": _pose(lifted, rot),
        "rotation_matrix": rot.tolist(),
        "u": [float(v) for v in u],
        "center_in_tcp": in_tcp(c),
        "tip_in_tcp": in_tcp(tip),
        "rear_in_tcp": in_tcp(rear),
        "axis_in_tcp": [float(v) for v in rot.T @ u],
        "center_world": [float(v) for v in c],
        "length_m": float(part["length_m"]),
        "width_m": float(part["width_m"]),
        "height_m": float(part["height_m"]),
        "grasp_height_m": float(z - table_z),
    }


def run(
    ctx: NodeContext,
    peg: dict[str, Any],
    socket: dict[str, Any],
    peg_arm: int,
    socket_arm: int,
    table_z: float = 0.0,
    pitch_deg: float = 60.0,
    peg_grasp_from_rear_m: float = 0.03,
    socket_grasp_from_rear_m: float = 0.03,
    peg_tcp_height_m: float = 0.030,
    socket_tcp_height_m: float = 0.032,
    standoff_m: float = 0.06,
    lift_m: float = 0.06,
    finger_reach_m: float = 0.024,
    finger_half_thick_m: float = 0.008,
    floor_clearance_m: float = 0.003,
) -> Output:
    up = np.array([0.0, 0.0, 1.0])
    common = dict(table_z=float(table_z), up=up, pitch_deg=pitch_deg, standoff_m=standoff_m, lift_m=lift_m,
                  finger_reach_m=finger_reach_m, finger_half_thick_m=finger_half_thick_m,
                  floor_clearance_m=floor_clearance_m)
    pp = _plan_part(peg, socket, peg_arm, grasp_from_rear_m=peg_grasp_from_rear_m,
                    tcp_height_m=peg_tcp_height_m, **common)
    sp = _plan_part(socket, peg, socket_arm, grasp_from_rear_m=socket_grasp_from_rear_m,
                    tcp_height_m=socket_tcp_height_m, **common)
    ev = (f"peg (arm {peg_arm}) grasp at {[round(pp['grasp_pose']['position'][k], 4) for k in 'xyz']}, "
          f"socket (arm {socket_arm}) grasp at {[round(sp['grasp_pose']['position'][k], 4) for k in 'xyz']}, "
          f"pitch {pitch_deg:.0f} deg")
    log.info("grasp plan", extra={"data": {"peg": pp, "socket": sp}})
    return {"route": "planned", "peg_plan": pp, "socket_plan": sp, "evidence": ev}
