"""grasping-direct-ik refine_top_down_grasp, adapted: top-down grasp pose for a perceived box, with the jaws turned clear of neighbours.

The grasping-direct-ik construction without ``geometry.top_down_grasp_candidates``
(not deployed here): the rotation is composed by ``robot.grasp_frame`` from a
world closing heading, so it is right for the hand that is on the arm.

- ``short_axis``: close across the OBB's shorter horizontal axis (a box).
- otherwise (a can, round in plan): try headings every 15 degrees within
  ``heading_window_deg`` of ``preferred_heading_deg`` (the jaw line the
  placement wants - across the basket's wider interior); of those
  whose open fingertips stay ``min_clearance_m`` clear of every obstacle
  footprint (so the open jaw does not land on a neighbouring can) the one
  needing the least wrist turn from the current rotation is used.

Both rotations that close along one line (heading and heading+180) are
candidates, so the wrist turns the short way.

The commanded pose is the hand's reported pose (``robot.get_ee_pose``); the
fingertip centre sits ``tcp_offset_m`` below it along the approach, so the
command is ``top - grasp_depth_m + tcp_offset_m`` (0.107 m measured on this arm,
not describe_arm's nominal 0.1).

``close_twist_deg``: on this connector the jaws physically close along the
hand axis a quarter turn from the ``close_axis`` describe_gripper declares
(seen in the wrist camera: at the start pose the fingers part along world y
while grasp_frame reports world x), so the heading asked of
``robot.grasp_frame`` is the wanted world heading minus this twist. ``compute_align_pose`` builds
the hover above it at the same rotation (pre-rotate, then descend).
"""

import json
import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict
    heading_deg: float
    clearance_m: float
    tcp_z: float


def _quat(r: dict[str, Any]) -> Rotation:
    return Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]])


def run(
    ctx: NodeContext,
    target_obb: dict,
    obstacles: Any = None,
    short_axis: bool = False,
    grasp_depth_m: float = 0.03,
    min_tcp_above_surface_m: float = 0.012,
    surface_z: float = 0.0,
    tcp_offset_m: float = 0.107,
    close_twist_deg: float = 90.0,
    finger_reach_m: float = 0.045,
    min_clearance_m: float = 0.03,
    preferred_heading_deg: float = 0.0,
    heading_window_deg: float = 90.0,
) -> Output:
    c = target_obb["center"]
    e = target_obb["extent"]
    cx, cy = float(c["x"]), float(c["y"])
    top = float(c["z"]) + float(e["z"])
    if isinstance(obstacles, str):
        obstacles = json.loads(obstacles) if obstacles else []
    obstacles = obstacles or []
    if short_axis:
        yaw = 2.0 * math.atan2(float(target_obb["orientation"]["z"]), float(target_obb["orientation"]["w"]))
        long_is_x = float(e["x"]) >= float(e["y"])
        headings = [math.degrees(yaw + (math.pi / 2.0 if long_is_x else 0.0))]
    else:
        headings = [float(h) for h in range(0, 180, 15)
                    if abs((h - preferred_heading_deg + 90.0) % 180.0 - 90.0) <= heading_window_deg]

    def clearance(hd: float) -> float:
        d = np.array([math.cos(math.radians(hd)), math.sin(math.radians(hd))])
        best = 1.0
        for ob in obstacles:
            oc = np.array([float(ob["x"]), float(ob["y"])])
            for s in (-1.0, 1.0):
                tip = np.array([cx, cy]) + s * finger_reach_m * d
                best = min(best, float(np.linalg.norm(tip - oc)) - float(ob.get("r", 0.03)))
        return best

    current = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    cur_r = _quat(current)
    options = []
    for h in headings:
        for hd in (h, h + 180.0):
            rot = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0},
                           close_heading_deg=float(hd) - close_twist_deg)["rotation"]
            options.append((clearance(h), float((cur_r.inv() * _quat(rot)).magnitude()), hd, rot))
    # Enough room for the open jaws first, then the least wrist turn.
    roomy = [o for o in options if o[0] >= min_clearance_m]
    if roomy:
        clear, best_ang, heading, best_rot = min(roomy, key=lambda o: o[1])
    else:
        clear, best_ang, heading, best_rot = max(options, key=lambda o: (o[0], -o[1]))
    tcp_z = max(top - grasp_depth_m, surface_z + min_tcp_above_surface_m)
    z = tcp_z + tcp_offset_m
    grasp = {"position": {"x": cx, "y": cy, "z": z}, "rotation": dict(best_rot)}
    logger.info("grasp", extra={"data": {"heading_deg": heading, "clearance_m": clear, "tcp_z": tcp_z,
                                          "wrist_turn_deg": math.degrees(best_ang)}})
    return {"grasp_pose": grasp, "heading_deg": float(heading),
            "clearance_m": float(clear), "tcp_z": float(tcp_z)}
