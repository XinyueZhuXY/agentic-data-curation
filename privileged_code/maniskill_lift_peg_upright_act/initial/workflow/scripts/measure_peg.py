"""Measure the lying peg from the fixed camera's depth: axis, far end, centre.

Pixels in a height band above the fitted table inside the reset area are the
peg (perceiving-objects-by-height's band, without the blob step: the hand
hanging over the peg can hide a stretch of it from the camera and split the
peg into two blobs). The long axis is the principal direction of the band's
footprint; the end facing the camera is never hidden, so it is measured
directly (a high percentile of the points along the axis) and the centre is
placed half the peg's length in from it. The near end is reported too, and
where both ends are seen the measured length checks the model.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_opening
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    peg_center: dict[str, float]
    peg_axis: dict[str, float]
    far_end: dict[str, float]
    near_end: dict[str, float]
    seen_length_m: float
    width_m: float
    n_points: int
    evidence: str


def _v(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=float)
    return np.asarray(v, dtype=float).reshape(3)


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    plane_point: Any,
    plane_normal: Any,
    camera_name: str = "base_camera",
    roi_center: Any = (0.615, 0.0, 0.0),
    roi_half_m: Any = (0.26, 0.16),
    min_height_m: float = 0.008,
    max_height_m: float = 0.07,
    length_m: float = 0.24,
    end_percentile: float = 99.5,
    min_points: int = 300,
) -> Output:
    cam = next(c for c in (observation.get("cameras") or []) if c.get("name") == camera_name)
    depth = np.asarray(cam["depth"], dtype=float)
    k = np.asarray(cam["intrinsics"], dtype=float)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    pc = np.stack([(us - k[0, 2]) * depth / k[0, 0], (vs - k[1, 2]) * depth / k[1, 1], depth], -1)
    r, t = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    world = pc @ R.T + np.array([t["x"], t["y"], t["z"]])
    p0, n = _vec(plane_point), _vec(plane_normal)
    n /= np.linalg.norm(n)
    hgt = (world - p0) @ n
    c = _vec(roi_center)
    box = (np.abs(world[..., 0] - c[0]) <= roi_half_m[0]) & (np.abs(world[..., 1] - c[1]) <= roi_half_m[1])
    mask = valid & box & (hgt >= min_height_m) & (hgt <= max_height_m)
    mask = binary_opening(mask, iterations=1)
    pts = world[mask]
    hs = hgt[mask]
    if len(pts) < min_points:
        return _none(f"only {len(pts)} px {min_height_m * 1000:.0f}-{max_height_m * 1000:.0f} mm above the table", len(pts))
    xy = pts[:, :2]
    mu = xy.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((xy - mu).T))
    axis = evecs[:, 1]
    if axis[0] < 0:
        axis = -axis                              # +axis points away from the robot, toward the camera
    side = np.array([-axis[1], axis[0]])
    a = (xy - mu) @ axis
    b = (xy - mu) @ side
    top = hs > 0.6 * np.percentile(hs, 98)        # top-face points: unbiased across the width
    b_mid = 0.5 * (np.percentile(b[top], 2) + np.percentile(b[top], 98))
    width = float(np.percentile(b[top], 98) - np.percentile(b[top], 2))
    a_far = float(np.percentile(a, end_percentile))
    a_near = float(np.percentile(a, 100 - end_percentile))
    far = mu + a_far * axis + b_mid * side
    near = mu + a_near * axis + b_mid * side
    center = far - 0.5 * length_m * axis
    top_z = float(np.percentile(hs, 98))
    ev = (f"{len(pts)} px; axis yaw {np.degrees(np.arctan2(axis[1], axis[0])):.1f} deg; seen length "
          f"{(a_far - a_near) * 1000:.0f} mm, width {width * 1000:.0f} mm, top {top_z * 1000:.0f} mm")
    log.info("peg", extra={"data": {"center": center.tolist(), "far": far.tolist(), "seen_len": a_far - a_near,
                                    "width": width, "top": top_z}})
    return {"route": "found", "peg_center": _v([center[0], center[1], 0.5 * top_z]),
            "peg_axis": _v([axis[0], axis[1], 0.0]), "far_end": _v([far[0], far[1], 0.5 * top_z]),
            "near_end": _v([near[0], near[1], 0.5 * top_z]), "seen_length_m": float(a_far - a_near),
            "width_m": width, "n_points": int(len(pts)), "evidence": ev}


def _none(why: str, n: int) -> Output:
    z = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {"route": "not_found", "peg_center": z, "peg_axis": z, "far_end": z, "near_end": z,
            "seen_length_m": 0.0, "width_m": 0.0, "n_points": n, "evidence": why}
