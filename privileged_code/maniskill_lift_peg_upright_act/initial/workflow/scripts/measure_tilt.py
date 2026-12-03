"""Read the held peg's lean from the fixed camera and the hand move that removes it.

Depth points between just above the table and just below the fingers, near the
hand's column, are the peg's lower part. Their principal direction is the peg's
axis (the camera sees the faces turned toward it, which run parallel to the
axis, so the direction is unbiased even though the points are one-sided). The
peg leans about its bottom end, which rests on the table; moving the grip point
from B + L*axis to B + L*up (L = bottom-to-grip length) stands it up, so the hand
is moved by L*(up - axis). If the peg's bottom is seen clear of the table, the
hand also comes down by that gap. With pitch_hand the hand instead turns with the
peg about the peg's bottom end by the measured lean, so no slip in the fingers is
needed: the grip point goes from B + L*axis to B + L*up and the hand's
orientation turns by the rotation taking axis to up.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    tilt_deg: float
    axis: dict[str, float]
    correct_pose: dict[str, Any]
    bottom_z_m: float
    n_points: int
    evidence: str


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    plane_point: Any,
    plane_normal: Any,
    tip_drop_m: float,
    camera_name: str = "base_camera",
    radius_m: float = 0.16,
    min_height_m: float = 0.01,
    below_tips_m: float = 0.015,
    peg_length_m: float = 0.24,
    grip_in_m: float = 0.03,
    gain: float = 1.0,
    tol_deg: float = 3.0,
    max_step_m: float = 0.08,
    min_points: int = 150,
    lift_tol_m: float = 0.008,
    settle_m: float = 0.002,
    press_m: float = 0.0,
    pitch_hand: bool = False,
    pad_half_m: float = 0.01,
    max_turn_deg: float = 35.0,
) -> Output:
    cam = next(c for c in (observation.get("cameras") or []) if c.get("name") == camera_name)
    ee = observation["arms"][0]["ee_pose"]
    e = np.array([ee["position"][k] for k in "xyz"], dtype=float)
    depth = np.asarray(cam["depth"], dtype=float)
    k = np.asarray(cam["intrinsics"], dtype=float)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    pc = np.stack([(us - k[0, 2]) * depth / k[0, 0], (vs - k[1, 2]) * depth / k[1, 1], depth], -1)
    r, t = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    world = pc @ R.T + np.array([t["x"], t["y"], t["z"]])
    p0 = np.array([plane_point[c] for c in "xyz"]) if isinstance(plane_point, dict) else np.asarray(plane_point, float)
    n = np.array([plane_normal[c] for c in "xyz"]) if isinstance(plane_normal, dict) else np.asarray(plane_normal, float)
    n = n / np.linalg.norm(n)
    hgt = (world - p0) @ n
    tips = e[2] - tip_drop_m - p0[2]
    near = np.linalg.norm(world[..., :2] - e[:2], axis=-1) < radius_m
    sel = valid & near & (hgt > min_height_m) & (hgt < tips - below_tips_m)
    pts = world[sel]
    stay = {"position": dict(ee["position"]), "rotation": dict(ee["rotation"])}
    if len(pts) < min_points:
        ev = f"only {len(pts)} peg points under the hand"
        log.info("tilt", extra={"data": {"n": int(len(pts)), "evidence": ev}})
        return {"route": "unseen", "tilt_deg": -1.0, "axis": {"x": 0.0, "y": 0.0, "z": 1.0}, "correct_pose": stay,
                "bottom_z_m": -1.0, "n_points": int(len(pts)), "evidence": ev}
    mu = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
    ax = vt[0] if vt[0] @ n > 0 else -vt[0]
    tilt = float(np.degrees(np.arccos(np.clip(ax @ n, -1, 1))))
    low = valid & near & (hgt > 0.002) & (hgt < tips - below_tips_m)
    bottom = float(np.percentile(hgt[low], 0.5))
    L = peg_length_m - grip_in_m                     # bottom end to grip point
    if pitch_hand:
        # turn hand and peg together about the peg's bottom end until the peg's axis is vertical
        Rh = Rotation.from_quat([ee["rotation"][c] for c in ("x", "y", "z", "w")]).as_matrix()
        approach = Rh[:, 2]
        grip = e + approach * (tip_drop_m - pad_half_m)
        bot = grip - L * ax
        turn_axis = np.cross(ax, n)
        sn = np.linalg.norm(turn_axis)
        ang = min(np.arcsin(min(sn, 1.0)) * gain, np.radians(max_turn_deg))
        Q = Rotation.from_rotvec(turn_axis / sn * ang).as_matrix() if sn > 1e-6 else np.eye(3)
        R2 = Q @ Rh
        grip2 = bot + Q @ (grip - bot)
        tgt = grip2 - R2[:, 2] * (tip_drop_m - pad_half_m) - press_m * n
        delta = tgt - e
        x, y, z, w = Rotation.from_matrix(R2).as_quat()
        rot = {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}
    else:
        delta = gain * L * (n - ax)
        if bottom > lift_tol_m:                      # hanging clear of the table: set it down first
            delta = delta - (bottom - settle_m) * n
        delta = delta - press_m * n
        horiz = delta - (delta @ n) * n
        hn = np.linalg.norm(horiz)
        if hn > max_step_m:
            delta = delta * (max_step_m / hn)
        tgt = e + delta
        rot = dict(ee["rotation"])
    correct = {"position": {"x": float(tgt[0]), "y": float(tgt[1]), "z": float(tgt[2])}, "rotation": rot}
    route = "upright" if tilt <= tol_deg else "tilted"
    ev = (f"{len(pts)} px; peg axis {tilt:.1f} deg from vertical toward ({ax[0]:.2f}, {ax[1]:.2f}); bottom "
          f"{bottom * 1000:.0f} mm up; hand move ({delta[0] * 1000:.0f}, {delta[1] * 1000:.0f}, {delta[2] * 1000:.0f}) mm")
    log.info("tilt", extra={"data": {"tilt_deg": tilt, "axis": ax.tolist(), "bottom": bottom, "n": int(len(pts)),
                                     "delta": delta.tolist()}})
    return {"route": route, "tilt_deg": tilt, "axis": {"x": float(ax[0]), "y": float(ax[1]), "z": float(ax[2])},
            "correct_pose": correct, "bottom_z_m": bottom, "n_points": int(len(pts)), "evidence": ev}
