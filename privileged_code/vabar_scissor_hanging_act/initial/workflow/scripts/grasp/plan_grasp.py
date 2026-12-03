"""Plan the top-down bow-rim grasp and choose the jaw heading whose hanging pose is reachable.

The jaws close across the outer rim of one handle bow (one finger inside its
aperture, closing axis perpendicular to the scissors' long axis, from robot.grasp_frame
so the hand's own closing axis is used); the other bow is the one hung. A parallel jaw has two
headings 180 deg apart; the scissors then hang from the hand in two mirror
configurations, so both the grasp and the derived hanging pose are checked with
robot.solve_ik before one is chosen.
"""
import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict[str, Any]
    hover_pose: dict[str, Any]
    lift_pose: dict[str, Any]
    bow_index: int
    heading_deg: float

def _R(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()


def _q(M):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(M).as_quat()
    return {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}


def _v(d):
    return np.array([float(d["x"]), float(d["y"]), float(d["z"])], dtype=np.float64)


def _d(v):
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def _hang_rotation(handle_dir, shank_out):
    """World rotation taking the lying scissors (handle along h, face up) to hanging:
    handle up, face normal along the shank outward axis (toward the robot)."""
    h = _v(handle_dir); h[2] = 0.0; h /= np.linalg.norm(h)
    u = _v(shank_out); u[2] = 0.0; u /= np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    src = np.column_stack([h, z, np.cross(h, z)])
    dst = np.column_stack([z, u, np.cross(z, u)])
    return dst @ src.T


def _hang_poses(R_grasp, p_grasp, bow, handle_dir, tip, shank_out, shank_z,
                pre_m, insert_m, lower_m, bow_lift_m):
    Rt = _hang_rotation(handle_dir, shank_out)
    Rh = Rt @ R_grasp
    d = Rt @ (bow - p_grasp)
    u = _v(shank_out); u[2] = 0.0; u /= np.linalg.norm(u)
    def tcp_for(s, dz):
        target = tip - s * u
        target[2] = shank_z + dz
        return target - d
    return Rh, tcp_for(-pre_m, bow_lift_m), tcp_for(insert_m, bow_lift_m), tcp_for(insert_m, bow_lift_m - lower_m)


def _ik_ok(ctx, pose):
    try:
        res = ctx.tool("robot.solve_ik", pose=pose)
    except Exception as exc:  # noqa: BLE001
        return False, {"error": str(exc)[:200]}
    ok = True
    if isinstance(res, dict):
        for key in ("success", "ok", "converged", "reachable"):
            if key in res:
                ok = bool(res[key]); break
        for key in ("position_error", "position_error_m", "error_m", "pos_err"):
            if key in res and res[key] is not None:
                ok = ok and float(res[key]) < 0.01
    brief = {k: (v if not isinstance(v, (list, dict)) or len(str(v)) < 200 else str(v)[:200]) for k, v in (res or {}).items()} if isinstance(res, dict) else str(res)[:200]
    return ok, brief


def run(ctx: NodeContext, grasp_point: dict, handle_dir: dict, bow_a: dict, bow_b: dict, table_z: float,
        shaft_tip: dict, fixture_axis: dict, shank_drop_m: float = 0.003,
        grasp_height_m: float = 0.016, hover_m: float = 0.10, lift_m: float = 0.17,
        pre_m: float = 0.07, bar_offset_m: float = 0.014, grasp_mode: str = "axis", insert_m: float = 0.024, lower_m: float = 0.012, bow_lift_m: float = 0.003) -> Output:
    h = _v(handle_dir); h[2] = 0.0; h /= np.linalg.norm(h)
    close = np.cross(h, np.array([0.0, 0.0, -1.0]))
    base = math.degrees(math.atan2(close[1], close[0]))
    tip = _v(shaft_tip)
    shank_z = float(shaft_tip["z"]) - shank_drop_m
    # bow that ends up nearest the work arm side (+y) is the one hung: the hand then sits on the arm side
    rows = []
    bows = [_v(bow_a), _v(bow_b)]
    for grip_i in (0, 1):
        hang_j = 1 - grip_i
        if grasp_mode == "center":  # across both inner bars, one finger in each bow
            p_grip = 0.5 * (bows[0] + bows[1])
        elif grasp_mode == "rim":
            out = bows[grip_i] - bows[hang_j]; out[2] = 0.0; out /= np.linalg.norm(out)
            p_grip = bows[grip_i] + bar_offset_m * out
        else:  # on the long axis at the perceived grasp station (pivot)
            p_grip = _v(grasp_point)
        p_grip[2] = float(table_z) + grasp_height_m
        for heading in (base, base + 180.0):
            frame = ctx.tool("robot.grasp_frame", approach={"x": 0.0, "y": 0.0, "z": -1.0}, close_heading_deg=heading)
            rot = dict(frame["rotation"])
            Rg = _R(rot)
            grasp_pose = {"position": _d(p_grip), "rotation": rot}
            Rh, pre, ins, low = _hang_poses(Rg, p_grip, bows[hang_j], handle_dir, tip, fixture_axis, shank_z,
                                            pre_m, insert_m, lower_m, bow_lift_m)
            ok_g, rg = _ik_ok(ctx, grasp_pose)
            ok_i, ri = _ik_ok(ctx, {"position": _d(ins), "rotation": _q(Rh)})
            ok_p, rp = _ik_ok(ctx, {"position": _d(pre), "rotation": _q(Rh)})
            rows.append({"heading": heading, "grip": grip_i, "bow": hang_j, "ok": [ok_g, ok_p, ok_i], "ins": _d(ins),
                         "ik_insert": ri, "grasp_rot": rot, "p_grip": _d(p_grip)})
    log.info("candidates", extra={"data": {"rows": rows}})
    good = [r for r in rows if all(r["ok"])]
    if not good:
        raise RuntimeError(f"no reachable grasp/hang combination: {[(r['heading'], r['bow'], r['ok']) for r in rows]}")
    # prefer the hand on the work-arm side (+y)
    best = max(good, key=lambda r: r["ins"]["y"])
    rot = best["grasp_rot"]
    p_grasp = _v(best["p_grip"])
    up = lambda dz: {"position": _d(p_grasp + np.array([0, 0, dz])), "rotation": rot}  # noqa: E731
    return {"grasp_pose": up(0.0), "hover_pose": up(hover_m), "lift_pose": up(lift_m),
            "bow_index": int(best["bow"]), "heading_deg": float(best["heading"])}
