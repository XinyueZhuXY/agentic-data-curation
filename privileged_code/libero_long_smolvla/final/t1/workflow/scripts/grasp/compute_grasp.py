"""Top-down grasp pose for a flat box lying on the table, from depth alone.

* Height: the hand's grip point closes ``grip_below_top_m`` below the box's
  measured top, but never lower than ``grip_above_table_m`` above the local
  table (the pad tips, ~1 cm below the grip point, then just clear it); the
  commanded pose is the hand frame ``robot.go_to_pose_cartesian`` servoes,
  which sits ``hand_to_pad_m`` above that grip point.
* Heading: the jaws close across the item's short horizontal axis (local x
  of the commanded frame is the closing axis on this hand). Of the two
  equivalent headings (h, h+180 deg) the one that leaves the last (wrist)
  joint nearest the middle of its travel is used - on the other branch it runs
  to within a few tenths of a radian of its stop and the servo stalls.
* Clearance: the fingers come down beside the item and the hand housing
  (about 21 cm along the closing axis) comes down to ~7 cm above the grip, so
  both footprints are checked against the scene camera's height map; when
  something taller stands there (a carton that fell next to the box, a can),
  the grasp slides along the box's long axis and/or turns the closing axis up
  to 35 deg off the short axis until both are clear. The jaws open to their
  full span (this hand's jaw command is a rate, so a partial opening cannot be
  held), which is what the footprints assume.
"""

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    push_plan: dict[str, Any] | None
    grasp_pose: dict[str, Any]
    open_fraction: float
    shift_m: float
    heading_deg: float
    turn_deg: float
    tilted_hover: dict[str, Any] | None
    evidence: str


def _camera(cameras: Any, name: str) -> dict[str, Any] | None:
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    return next((c for c in cameras or [] if c.get("name") == name), None)


def _world_points(frame: dict[str, Any]) -> np.ndarray:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    cam = np.stack([(us[valid] - k[0, 2]) * z / k[0, 0], (vs[valid] - k[1, 2]) * z / k[1, 1], z], axis=-1)
    rot, pos = frame["pose"]["rotation"], frame["pose"]["position"]
    r = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    return cam @ r.T + np.array([pos["x"], pos["y"], pos["z"]])


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def run(
    ctx: NodeContext,
    target_obb: dict[str, Any],
    cameras: Any,
    surface_z: float,
    camera_name: str = "agentview",
    hand_to_pad_m: float = 0.107,
    grip_below_top_m: float = 0.0075,
    grip_above_table_m: float = 0.0105,
    finger_half_m: float = 0.013,
    obstacle_height_m: float = 0.045,
    housing_clear_m: float = 0.055,
    max_obstacle_m: float = 0.20,
    clear_points: int = 30,
    tilt_radius_m: float = 0.75,
    tilt_deg: float = 40.0,
    tilt_hover_m: float = 0.15,
    housing_half_along_m: float = 0.105,
    housing_half_across_m: float = 0.04,
) -> Output:
    c, e, q = target_obb["center"], target_obb["extent"], target_obb["orientation"]
    rot = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    long_ax = rot[:, 0].copy(); long_ax[2] = 0.0; long_ax /= np.linalg.norm(long_ax)
    short_ax = np.array([-long_ax[1], long_ax[0], 0.0])
    width = 2.0 * float(e["y"])
    item_h = 2.0 * float(e["z"])
    try:
        span = float(ctx.tool("robot.describe_gripper").get("span_m") or 0.08)
    except Exception:  # noqa: BLE001
        span = 0.08
    opening = span
    centre = np.array([float(c["x"]), float(c["y"])])

    # Clearance. The fingers come down beside the box, and the hand's housing,
    # some 21 cm long along the closing axis, comes down to ~7 cm above the
    # grip point - low enough to land on a carton or a can standing within
    # ~10 cm of the box along that axis. Candidate grasps slide along the
    # box's long axis (up to 3.5 cm, the pads then still on the box end) and turn the closing axis up to +-35 deg off the short
    # axis (the 4 cm box still spans at most 5.2 cm across the jaws); each is
    # scored by the scene camera's points that stand taller than the box inside
    # the finger sweeps or the housing footprint, and the cheapest clear one
    # (smallest turn, then smallest slide) is used.
    table = float(c["z"]) - float(e["z"])
    shift, tilt = 0.0, 0.0
    push_plan = None
    report = {}
    cam = _camera(cameras, camera_name)
    if cam is not None:
        pts = _world_points(cam)
        near = pts[np.linalg.norm(pts[:, :2] - centre, axis=1) < 0.18]
        hgt = near[:, 2] - table
        # anything standing on the table where a finger comes down (a carton,
        # or the other box lying alongside) blocks that finger
        low = hgt[hgt < 0.5 * item_h]
        t_loc = float(np.median(low)) if low.size > 50 else 0.0
        finger_pts = near[(hgt > t_loc + 0.5 * (item_h - t_loc)) & (hgt < max_obstacle_m), :2] - centre
        housing_pts = near[(hgt > housing_clear_m) & (hgt < max_obstacle_m), :2] - centre
        options = []
        for t in (0.0, 15.0, -15.0, 25.0, -25.0, 35.0, -35.0):
            for s in (0.0, 0.01, -0.01, 0.02, -0.02, 0.03, -0.03, 0.035, -0.035):
                options.append((abs(t) / 10.0 + abs(s) / 0.02, t, s))
        options.sort()
        best = None
        for cost, t, s in options:
            th = math.radians(t)
            j = math.cos(th) * short_ax[:2] + math.sin(th) * long_ax[:2]
            p = np.array([-j[1], j[0]])
            o = s * long_ax[:2]
            fa, fb = (finger_pts - o) @ j, (finger_pts - o) @ p
            ha, hb = (housing_pts - o) @ j, (housing_pts - o) @ p
            fingers = int(np.sum((np.abs(fb) < finger_half_m + 0.004) & (np.abs(fa) > 0.5 * opening - 0.006)
                                 & (np.abs(fa) < 0.5 * opening + 0.015)))
            housing = int(np.sum((np.abs(hb) < housing_half_across_m) & (np.abs(ha) < housing_half_along_m)))
            score = 3 * fingers + housing
            report[f"{t:+.0f}/{s * 1000:+.0f}"] = score
            if best is None or score < best[0]:
                best = (score, t, s)
            if score < clear_points:
                best = (score, t, s)
                break
        best_score, tilt, shift = best
        if best_score >= clear_points:
            # No clear grasp: plan to push the worst obstacle away from the box,
            # along the side of the untilted jaw axis that holds most of it.
            j0 = short_ax[:2]
            p0 = np.array([-j0[1], j0[0]])
            ha0, hb0 = housing_pts @ j0, housing_pts @ p0
            inside = housing_pts[(np.abs(hb0) < housing_half_across_m) & (np.abs(ha0) < housing_half_along_m)]
            flat_block = len(inside) == 0
            if flat_block:
                inside = finger_pts
            side = inside[(inside @ j0) > 0] if np.sum((inside @ j0) > 0) >= np.sum((inside @ j0) < 0) \
                else inside[(inside @ j0) < 0]
            cen = side.mean(axis=0)
            dirv = cen / max(1e-6, float(np.linalg.norm(cen)))
            near_face = float(np.percentile(side @ dirv, 2))
            push_plan = {"start": [float(centre[0] + dirv[0] * (near_face - 0.05)),
                                   float(centre[1] + dirv[1] * (near_face - 0.05))],
                         "dir": [float(dirv[0]), float(dirv[1])], "table_z": table,
                         "obstacle_xy": [float(centre[0] + cen[0]), float(centre[1] + cen[1])],
                         "points": int(len(side)), "best_score": int(best_score),
                         "mode": "drag" if flat_block else "push",
                         "box_xy": [float(centre[0]), float(centre[1])],
                         "press_hand_z": float(table + item_h + hand_to_pad_m + 0.007),
                         "item_top_h": float(item_h),
                         "obstacle_top_h": float(np.percentile(
                             hgt[np.linalg.norm(near[:, :2] - (centre + cen), axis=1) < 0.04], 95))
                         if np.any(np.linalg.norm(near[:, :2] - (centre + cen), axis=1) < 0.04) else 0.15}
        th = math.radians(tilt)
        jaw = math.cos(th) * short_ax[:2] + math.sin(th) * long_ax[:2]
        short_ax = np.array([jaw[0], jaw[1], 0.0])
    blocked_report = report
    gx, gy = centre + shift * long_ax[:2]
    # grip point a little below the measured top, never closer to the table than the pads allow
    pad_z = max(table + grip_above_table_m, table + item_h - grip_below_top_m)
    hand_z = pad_z + hand_to_pad_m

    # Heading. The jaws of this hand close along the commanded frame's local
    # x axis - the wrist camera, rigidly mounted with the same rotation, sees
    # its two fingers side by side along its image x - so the target rotation
    # is built here as a downward frame whose local x lies on the item's short
    # axis, rather than through robot.grasp_frame (whose stated closing axis,
    # local y, is a quarter turn off on this connector). Of the two equivalent
    # headings (h, h+180) take the one that leaves the last (wrist) joint
    # nearest the middle of its travel: a downward hand turns about world z
    # with that joint, so the joint changes by minus the heading change.
    heading = math.degrees(math.atan2(short_ax[1], short_ax[0]))
    here = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]
    r_here = Rotation.from_quat([here["x"], here["y"], here["z"], here["w"]]).as_matrix()
    h_now = math.degrees(math.atan2(r_here[1, 0], r_here[0, 0]))
    q_last, lo_last, hi_last = 0.0, -2.9, 2.9
    try:
        joints = ctx.tool("robot.get_joint_state").get("joints", [])
        last = joints[-1]
        q_last, lo_last, hi_last = float(last["position"]), float(last["limit"]["lower"]), float(last["limit"]["upper"])
    except Exception:  # noqa: BLE001
        pass
    mid = 0.5 * (lo_last + hi_last)
    best = None
    d0 = _wrap(heading - h_now)
    for delta in (d0, d0 - 180.0 if d0 > 0 else d0 + 180.0):
        predicted = q_last - math.radians(delta)
        margin = min(predicted - lo_last, hi_last - predicted)
        if best is None or abs(predicted - mid) < best[0]:
            best = (abs(predicted - mid), _wrap(h_now + delta), predicted, margin, delta)
    _, heading, predicted, margin, turn_deg = best
    down = Rotation.from_euler("z", heading, degrees=True).as_matrix() @ np.diag([1.0, -1.0, -1.0])
    # Far reach. Beyond ``tilt_radius_m`` from the arm's column a vertical hand
    # puts the wrist out of reach (a falling carton can throw a box to the
    # table's front edge). Pitching the hand about its closing axis keeps both
    # pads level on the box while the fingers point outward, which brings the
    # wrist back by ~``hand_to_pad_m``+flange x sin(tilt).
    reach = math.hypot(gx, gy)
    tilted_hover = None
    approach = np.array([0.0, 0.0, -1.0])
    pitch = 0.0
    if reach > tilt_radius_m:
        pitch = tilt_deg
        u = np.array([gx, gy, 0.0]) / reach
        cands = []
        for sgn in (1.0, -1.0):
            r = down @ Rotation.from_euler("x", sgn * pitch, degrees=True).as_matrix()
            cands.append((float(r[:, 2] @ u), r))
        down = max(cands, key=lambda c: c[0])[1]
        approach = down[:, 2]
    x, y, z, w = Rotation.from_matrix(down).as_quat()
    rotation = {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}
    grip = np.array([gx, gy, pad_z])
    hand = grip - hand_to_pad_m * approach
    hand_z = float(hand[2])
    grasp_pose = {"position": {"x": float(hand[0]), "y": float(hand[1]), "z": hand_z}, "rotation": dict(rotation)}
    if pitch:
        hv = hand - tilt_hover_m * approach
        tilted_hover = {"position": {"x": float(hv[0]), "y": float(hv[1]), "z": float(hv[2])},
                        "rotation": dict(rotation)}
    ev = (f"grasp at ({gx:.3f}, {gy:.3f}) pad z {pad_z:.3f} hand z {hand_z:.3f}, heading {heading:.0f} deg, pitch {pitch:.0f} deg at reach {reach:.3f} "
          f"(wrist joint {q_last:.2f} -> {predicted:.2f}, margin {margin:.2f}), shift {shift * 1000:+.0f} mm, turn {tilt:+.0f} deg, opening {opening * 1000:.0f} mm, "
          f"finger hits {blocked_report}")
    logger.info("[grasp] " + ev, extra={"data": {"shift": shift, "hits": blocked_report, "margin": margin}})
    if push_plan is not None:
        logger.info("[grasp] blocked: no clear grasp (best score %d); push plan %s", push_plan["best_score"], push_plan)
    return {"route": "blocked" if push_plan is not None else "clear", "push_plan": push_plan,
            "grasp_pose": grasp_pose, "open_fraction": float(opening / span), "shift_m": float(shift),
            "heading_deg": float(heading), "turn_deg": float(turn_deg), "tilted_hover": tilted_hover,
            "evidence": ev}
