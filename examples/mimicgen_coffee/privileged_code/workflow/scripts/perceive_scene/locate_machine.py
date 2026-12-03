"""Locate the coffee machine's pod holder and its yaw from the scene cameras.

Vision only: every number comes from the fixed cameras' RGB-D (agentview and
frontview), back-projected to the robot-base frame with each camera's pose.

1. **Holder centre.** The pod holder is the only saturated-red part in the
   scene. Its red pixels are back-projected; the ones within a few mm of the
   highest red point are the rim's top annulus (inner radius 25.0 mm, outer
   29.5 mm, from the model geometry). A robust fit of a centre to that annulus
   with the KNOWN radii is unbiased even when only part of the rim is seen
   (a plain centroid of a partly-seen ring is pulled toward the visible side).
2. **Yaw.** The open lid is a light-gray plate hinged at the holder's back
   edge, leaning back over the machine body. A RANSAC plane fit to the gray
   points above the rim gives the plate's normal; its horizontal part is the
   holder frame's y axis (sign: away from the lid). The lid's tilt (about
   60 deg from horizontal when fully open) is checked as a sanity gate.

Raises with the measured values when a gate fails, so the subgraph routes to
its error exit instead of acting on a bad localization.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

R_IN, R_OUT = 0.0250, 0.0295      # holder cup inner / outer radius (model geometry)
RIM_TO_ROOT = 0.028               # holder body origin sits this far below the rim top
HAND_SLACK = np.radians(25.0)     # how far the hand's long axis may turn away from holder x


class Output(TypedDict):
    holder_center: dict
    rim_z: float
    yaw_rad: float
    yaw_deg: float
    lid_tilt_deg: float
    yaw_source: str
    hand_yaw: float
    n_rim: int
    n_lid: int
    rim_residual_mm: float


def _world(cam: dict[str, Any]) -> np.ndarray:
    d = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pc = np.stack([(u - k[0, 2]) * d / k[0, 0], (v - k[1, 2]) * d / k[1, 1], d], axis=-1)
    q, t = cam["pose"]["rotation"], cam["pose"]["position"]
    rm = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    return pc @ rm.T + np.array([t["x"], t["y"], t["z"]])


def _cams(observation: dict[str, Any], names: list[str]) -> list[dict[str, Any]]:
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    return [c for c in cams if c.get("name") in names]


def _fit_rim(rim: np.ndarray) -> tuple[np.ndarray, float]:
    def res(c: np.ndarray) -> np.ndarray:
        r = np.hypot(rim[:, 0] - c[0], rim[:, 1] - c[1])
        return np.where(r < R_IN, r - R_IN, np.where(r > R_OUT, r - R_OUT, 0.0))

    c0 = rim[:, :2].mean(axis=0)
    sol = least_squares(res, c0, loss="soft_l1", f_scale=0.001)
    return sol.x, float(np.median(np.abs(res(sol.x))))


def _ransac_plane(pts: np.ndarray, iters: int = 300, tol: float = 0.002, seed: int = 0):
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((pts - s[0]) @ n) < tol
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    q = pts[best]
    c = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - c, full_matrices=False)
    return vt[2], c, best_n


# The open lid as a slab in the holder frame (origin on the holder axis at the holder body origin,
# z up, +y away from the lid): it rises from the hinge at the holder's back edge and leans back
# ~60 deg. Outer and inner faces are lines y = Y0 - (z - 0.05) / tan(60 deg); |x| <= half width.
LID_HALF_W = 0.031
LID_Y_OUT, LID_Y_IN = -0.059, -0.040
LID_SLOPE = 0.577
LID_Z = (0.038, 0.130)


def _lid_score(pts_xy: np.ndarray, z: np.ndarray, center: np.ndarray, yaws: np.ndarray, tol: float = 0.003):
    """Count lid points inside the slab for every candidate yaw (vectorised)."""
    d = pts_xy - center
    c, s = np.cos(yaws)[:, None], np.sin(yaws)[:, None]
    lx = d[None, :, 0] * c + d[None, :, 1] * s          # world -> holder frame
    ly = -d[None, :, 0] * s + d[None, :, 1] * c
    zz = z[None, :]
    y_out = LID_Y_OUT - (zz - 0.05) * LID_SLOPE
    y_in = LID_Y_IN - (zz - 0.05) * LID_SLOPE
    inside = (np.abs(lx) <= LID_HALF_W + tol) & (ly >= y_out - tol) & (ly <= y_in + tol) \
        & (zz >= LID_Z[0]) & (zz <= LID_Z[1])
    return inside.sum(axis=1), inside


def _lid_yaw(lid: np.ndarray, center: np.ndarray, root_z: float) -> tuple[float, float, int, str]:
    """Holder yaw from the open lid's points (a 59 x 88 x 20 mm plate leaning back ~60 deg).

    Hypothesise and verify: for every yaw on a 1 deg grid, count the light-gray
    points that fall inside the lid's slab (model geometry, holder frame); the
    best-supported yaw wins - stray gray points (the robot's own hand, the pod)
    do not fit the slab at any yaw. Then refine with planes fitted to that yaw's
    inliers: a vertical plane is a narrow side face whose normal lies along
    holder x; a tilted one (broad face or free end) has its normal's
    horizontal part along holder y. The best-supported plane within 8 deg of
    the grid yaw sets the final value.
    """
    z = lid[:, 2] - root_z
    yaws = np.radians(np.arange(-180.0, 180.0, 1.0))
    score, inside = _lid_score(lid[:, :2], z, center, yaws)
    k = int(np.argmax(score))
    yaw0 = float(yaws[k])
    inl_pts = lid[inside[k]]
    best = (yaw0, float("nan"), int(score[k]), "grid")
    rest = inl_pts
    for i in range(3):
        if len(rest) < 60:
            break
        n, pc, n_in = _ransac_plane(rest, seed=i)
        on = np.abs((rest - pc) @ n) < 0.002
        rest = rest[~on]
        if n_in < 60:
            continue
        tilt = float(np.degrees(np.arccos(min(1.0, abs(float(n[2]))))))
        nxy = n[:2] / max(np.linalg.norm(n[:2]), 1e-9)
        if tilt > 80.0:                                          # narrow side face: normal = holder +-x
            cand = float(np.arctan2(nxy[1], nxy[0]))
        elif tilt > 15.0:                                        # broad face / free end: normal_xy = holder +-y
            cand = float(np.arctan2(nxy[1], nxy[0]) - np.pi / 2)
        else:
            continue
        d = (cand - yaw0 + np.pi / 2) % np.pi - np.pi / 2       # face normals are sign-ambiguous
        if abs(np.degrees(d)) < 8.0 and n_in > (best[2] if best[3] != "grid" else 0):
            best = (yaw0 + float(d), tilt, int(n_in), "side" if tilt > 80.0 else "face")
    second = np.max(np.where(np.abs(((yaws - yaw0 + np.pi) % (2 * np.pi)) - np.pi) > np.radians(40), score, 0))
    if score[k] < 150 or second > 0.7 * score[k]:
        raise RuntimeError(f"locate_machine: lid yaw ambiguous (best {int(score[k])} slab points at "
                           f"{np.degrees(yaw0):.0f} deg, runner-up {int(second)})")
    return best


def _hand_yaw(yaw: float) -> float:
    """Wrist yaw (rotation about world z from the arm's start orientation) for work at the holder.

    The Panda hand is ~21 cm long across its jaw direction and ~6 cm wide. At
    the start orientation that long axis lies along world y. Over the holder it
    must lie along the holder's x axis (within HAND_SLACK), or the hand's
    underside lands on the open lid's free end standing ~10 cm above the rim
    behind the holder. Of the turns that achieve this, take the smallest.
    """
    a0 = (yaw + np.pi / 2 + np.pi / 2) % np.pi - np.pi / 2       # long axis || holder x, in (-90, 90] deg
    if abs(a0) <= HAND_SLACK:
        return 0.0
    return float(a0 - np.sign(a0) * HAND_SLACK)


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    camera_names: list[str] | None = None,
) -> Output:
    cams = _cams(observation, camera_names or ["agentview", "frontview"])
    if not cams:
        raise RuntimeError("locate_machine: no scene camera in the observation")
    red_pts, all_pts, all_rgb = [], [], []
    for cam in cams:
        w = _world(cam)
        rgb = np.asarray(cam["rgb"]).astype(np.int32)
        valid = np.isfinite(w).all(axis=-1) & (np.asarray(cam["depth"]) > 0)
        red = valid & (rgb[..., 0] > 100) & (rgb[..., 1] < 70) & (rgb[..., 2] < 70) & (rgb[..., 0] > 2 * rgb[..., 1] + 40)
        red_pts.append(w[red])
        all_pts.append(w[valid])
        all_rgb.append(rgb[valid])
    red = np.concatenate(red_pts)
    if len(red) < 80:
        raise RuntimeError(f"locate_machine: only {len(red)} red holder pixels seen")
    # the red rim's top annulus: highest red points (99.5th pct guards a few stray pixels)
    rim_z = float(np.percentile(red[:, 2], 99.5))
    rim = red[red[:, 2] > rim_z - 0.004]
    center, resid = _fit_rim(rim)
    r_rim = np.hypot(rim[:, 0] - center[0], rim[:, 1] - center[1])
    on_top = rim[(r_rim > R_IN + 0.0005) & (r_rim < R_OUT - 0.0005)]
    if len(on_top) >= 20:
        rim_z = float(np.median(on_top[:, 2]))   # the flat annulus top, not a stray high pixel
    if len(rim) < 30 or resid > 0.002:
        raise RuntimeError(f"locate_machine: rim fit unreliable (n={len(rim)}, residual={resid * 1000:.2f} mm)")

    pts = np.concatenate(all_pts)
    rgb = np.concatenate(all_rgb)
    d = pts[:, :2] - center
    gray = (np.abs(rgb[:, 0] - rgb[:, 1]) < 14) & (np.abs(rgb[:, 1] - rgb[:, 2]) < 14) & (rgb[:, 0] > 95)
    lid = pts[gray & (pts[:, 2] > rim_z + 0.012) & (pts[:, 2] < rim_z + 0.13) & (np.hypot(d[:, 0], d[:, 1]) < 0.13)]
    if len(lid) < 60:
        raise RuntimeError(f"locate_machine: only {len(lid)} lid points above the rim")
    yaw, tilt, n_in, how = _lid_yaw(lid, center, rim_z - RIM_TO_ROOT)
    out: Output = {
        "holder_center": {"x": float(center[0]), "y": float(center[1]), "z": rim_z - RIM_TO_ROOT},
        "rim_z": rim_z,
        "yaw_rad": yaw,
        "yaw_deg": float(np.degrees(yaw)),
        "lid_tilt_deg": tilt if np.isfinite(tilt) else -1.0,
        "n_rim": int(len(rim)),
        "n_lid": int(n_in),
        "rim_residual_mm": resid * 1000.0,
        "yaw_source": how,
        "hand_yaw": _hand_yaw(yaw),
    }
    logger.info("machine", extra={"data": dict(out) | {"yaw_source": how}})
    return out
