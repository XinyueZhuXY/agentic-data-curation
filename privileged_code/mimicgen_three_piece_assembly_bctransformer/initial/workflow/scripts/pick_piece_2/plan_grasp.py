"""Grasp plan from the object's exact privileged pose (adapted from the
grasping-direct-ik contract: pre-rotated hover, straight approach, close).

Reach-aware approach: at the far edge of the workspace (radius ~0.78 m from
the arm column) a vertical top-down grasp drives robot0_joint2 and
robot0_joint4 onto their stops during the descent, and the OSC servo can then
no longer move the hand at all.  The approach axis is therefore tilted
outward (in the vertical plane through the arm column) by an angle that grows
from 0 at `tilt_start_r` to `max_tilt_deg` at `tilt_full_r`; the wrist then
sits that much closer to the column.  The hand's closing axis still comes
from robot.grasp_frame at `close_heading_deg`.

The connector TCP sits `tcp_to_site_m` behind the fingertip site along the
approach axis, so TCP = site - tcp_to_site_m * approach.
"""
import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict
    hover_pose: dict
    object_position: dict
    tilt_deg: float


def run(ctx: NodeContext, object_name: str, close_heading_deg: float, site_dz: float,
        hover_back_m: float, tcp_to_site_m: float = 0.107, max_tilt_deg: float = 0.0,
        tilt_start_r: float = 0.60, tilt_full_r: float = 0.78, tilt_ref_name: str = "",
        max_in_tilt_deg: float = 0.0, in_start_r: float = 0.46, in_full_r: float = 0.36,
        tilt_use_max_radius: bool = False) -> Output:
    obj = ctx.tool("sim.get_object_pose", object_name=object_name)["pose"]["position"]
    ox, oy, oz = float(obj["x"]), float(obj["y"]), float(obj["z"])
    r = math.hypot(ox, oy)
    # the tilt is chosen for where the hand must END (the placement target),
    # since the held part has to stay level all the way there
    if tilt_ref_name:
        ref = ctx.tool("sim.get_object_pose", object_name=tilt_ref_name)["pose"]["position"]
        rx, ry = float(ref["x"]), float(ref["y"])
    else:
        rx, ry = ox, oy
    rr = math.hypot(rx, ry)
    if tilt_use_max_radius and r > rr:
        # the grasp itself is the farther end: tilt for the grasp location
        rx, ry, rr = ox, oy, r
    frac = min(1.0, max(0.0, (rr - tilt_start_r) / max(tilt_full_r - tilt_start_r, 1e-6)))
    frac_in = min(1.0, max(0.0, (in_start_r - rr) / max(in_start_r - in_full_r, 1e-6)))
    tilt = math.radians(max_tilt_deg) * frac - math.radians(max_in_tilt_deg) * frac_in
    if tilt_ref_name and tilt > 0 and not (tilt_use_max_radius and rr == r):
        # an outward tilt chosen for a far target is infeasible at a near,
        # folded grasp (finger lands on the part; joint6 near its stop)
        tilt *= min(1.0, max(0.0, (r - 0.45) / 0.15))
    ux, uy = (rx / rr, ry / rr) if rr > 1e-6 else (1.0, 0.0)
    a = (math.sin(tilt) * ux, math.sin(tilt) * uy, -math.cos(tilt))
    frame = ctx.tool("robot.grasp_frame", approach={"x": a[0], "y": a[1], "z": a[2]},
                     close_heading_deg=float(close_heading_deg))
    rot = dict(frame["rotation"])
    site = (ox, oy, oz + site_dz)
    tcp = [site[i] - tcp_to_site_m * a[i] for i in range(3)]
    hov = [tcp[i] - hover_back_m * a[i] for i in range(3)]
    grasp = {"position": {"x": tcp[0], "y": tcp[1], "z": tcp[2]}, "rotation": rot}
    hover = {"position": {"x": hov[0], "y": hov[1], "z": hov[2]}, "rotation": rot}
    logger.info("plan_grasp", extra={"data": {"object": obj, "r": r, "ref_r": rr, "tilt_deg": math.degrees(tilt),
                                               "grasp": grasp, "frame": frame}})
    return {"grasp_pose": grasp, "hover_pose": hover, "object_position": dict(obj),
            "tilt_deg": math.degrees(tilt)}
