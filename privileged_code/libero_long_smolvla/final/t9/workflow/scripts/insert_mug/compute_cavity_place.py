"""Where the held mug goes inside the microwave cavity, as hand poses.

The cavity is placed from the camera-measured microwave origin with the
fixture's model geometry (floor, ceiling, walls, door line). The mug target
is given as its body origin relative to the microwave origin; the hand pose
follows from the grasp the mug was actually taken with (TCP relative to the
camera-measured mug centre), so a grasp a few millimetres off the plan moves
the target with it. The wrist keeps the pitched grasp rotation throughout:
the tilt is what keeps the hand outside, below and behind the cavity ceiling
while the fingers are inside.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

_FLOOR_Z = 0.024           # cavity floor top above the microwave origin
_CEIL_Z = 0.168            # cavity ceiling underside
_FRONT_Y = -0.088          # front edge of ceiling and side walls
_DOOR_INNER_Y = -0.091     # inner face of the closed door
_CAV_X = (-0.1435, 0.0635)
_BACK_Y = 0.0805
_MUG_REAR = 0.065          # mug body extent behind its origin (away from the handle)
_MUG_HANDLE = 0.068        # handle tip ahead of its origin
_MUG_RADIUS = 0.047


class Output(TypedDict):
    entry_pose: dict
    place_pose: dict
    retreat_pose: dict
    place_tcp: dict
    origin_target: dict
    margins_mm: dict


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _v3(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def run(
    ctx: NodeContext,
    mw_origin: dict,
    mug_origin: dict,
    grasp_tcp: dict,
    grasp_pose: dict,
    approach: dict,
    table_z: float,
    target_x_rel: float = -0.040,
    target_y_rel: float = -0.015,
    floor_clear_m: float = 0.004,
    entry_lift_m: float = 0.008,
    retreat_m: float = 0.07,
    tcp_offset_m: float = 0.107,
) -> Output:
    mw = _vec(mw_origin)
    a = _vec(approach)
    tcp_g = _vec(grasp_tcp)
    org = _vec(mug_origin)
    # TCP relative to the mug origin on the table, fixed by the grasp
    rel = tcp_g - np.array([org[0], org[1], float(table_z)])
    origin_t = np.array([mw[0] + target_x_rel, mw[1] + target_y_rel, mw[2] + _FLOOR_Z + floor_clear_m])
    tcp_place = origin_t + rel
    tcp_entry = tcp_place + np.array([0.0, 0.0, entry_lift_m])
    tcp_retreat = tcp_place - retreat_m * a
    rot = grasp_pose["rotation"]

    def hand(tcp: np.ndarray) -> dict:
        return {"position": _v3(tcp - tcp_offset_m * a), "rotation": rot}

    oy = origin_t[1] - mw[1]
    ox = origin_t[0] - mw[0]
    margins = {
        "door_mm": float((oy - _MUG_HANDLE - _DOOR_INNER_Y) * 1000),
        "back_mm": float((_BACK_Y - (oy + _MUG_REAR)) * 1000),
        "left_mm": float((ox - _MUG_RADIUS - _CAV_X[0]) * 1000),
        "right_mm": float((_CAV_X[1] - (ox + _MUG_RADIUS)) * 1000),
        "ceiling_mm": float((mw[2] + _CEIL_Z - (origin_t[2] + 0.103 + entry_lift_m)) * 1000),
    }
    return {
        "entry_pose": hand(tcp_entry),
        "place_pose": hand(tcp_place),
        "retreat_pose": hand(tcp_retreat),
        "place_tcp": _v3(tcp_place),
        "origin_target": _v3(origin_t),
        "margins_mm": margins,
    }
