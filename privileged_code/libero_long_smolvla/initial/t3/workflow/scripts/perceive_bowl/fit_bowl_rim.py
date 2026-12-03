"""Fit a bowl's rim circle to the blob perceiving-objects-by-height found.

From an oblique scene camera the near side of a bowl's footprint is seen and the
far side is not, so a footprint box is biased toward the camera; the rim -- the
top ``rim_band_m`` of the blob -- is seen all the way round (outside near, inside
far). The rim points are fitted with a circle: RANSAC over three-point circles with
the radius bounded to ``rim_radius_range_m``, then a least-squares refit on the
inliers. The blob is also checked against a bowl's size (``height_range_m`` and the
footprint) so a different object that happened to be the largest blob is
reported as not_found instead of grasped.

When the bowl touches something else of similar height in the image (the open
drawer's handle, a fallen bottle) the height skill merges them into one blob and
rejects it; then the rim is searched in the whole view instead: every depth point
in the rim's height band (``rim_band_abs_m`` above the support) inside the work area
is fitted the same way, which a line (a handle, a wall top) or a small circle (a
bottle) cannot win against a full rim.

Returns the rim centre (on the plane, z mid-height), radius and height, the support
height under it, and an upright OBB of the bowl.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    center: dict[str, float]
    rim_z: float
    rim_radius_m: float
    support_z: float
    obb: dict[str, Any]
    evidence: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _v3(a: np.ndarray) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _circle_lsq(xy: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.column_stack([2 * xy, np.ones(len(xy))])
    b = (xy ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    c = sol[:2]
    return c, float(np.sqrt(max(sol[2] + c @ c, 0.0)))


def _ransac_circle(xy: np.ndarray, r_lo: float, r_hi: float, tol: float, iters: int = 400):
    rng = np.random.default_rng(0)
    best_c, best_n = None, 0
    for _ in range(iters):
        c, r = _circle_lsq(xy[rng.choice(len(xy), 3, replace=False)])
        if not r_lo <= r <= r_hi:
            continue
        n = int((np.abs(np.linalg.norm(xy - c, axis=1) - r) < tol).sum())
        if n > best_n:
            best_c, best_n, best_r = c, n, r
    if best_c is None:
        return None
    inl = np.abs(np.linalg.norm(xy - best_c, axis=1) - best_r) < tol
    c, r = _circle_lsq(xy[inl])
    inl = np.abs(np.linalg.norm(xy - c, axis=1) - r) < tol
    return c, r, inl


def _scene_rim_points(observation: dict[str, Any], camera_name: str, p0: np.ndarray, n: np.ndarray,
                      band: Any, area: Any) -> np.ndarray:
    from scipy.spatial.transform import Rotation  # noqa: PLC0415

    cams = (observation or {}).get("cameras") or []
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    if cam is None:
        return np.zeros((0, 3))
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    hh, ww = depth.shape
    us, vs = np.meshgrid(np.arange(ww), np.arange(hh))
    valid = np.isfinite(depth) & (depth > 0)
    pc = np.stack([(us - k[0, 2]) * depth / k[0, 0], (vs - k[1, 2]) * depth / k[1, 1], depth], axis=-1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    world = pc @ Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix().T + np.array([p["x"], p["y"], p["z"]])
    h = (world - p0) @ n
    m = (valid & (h >= band[0]) & (h <= band[1]) & (world[..., 0] >= area[0][0]) & (world[..., 0] <= area[0][1])
         & (world[..., 1] >= area[1][0]) & (world[..., 1] <= area[1][1]))
    return world[m]


def run(
    ctx: NodeContext,
    cloud: Any,
    plane_point: Any,
    plane_normal: Any,
    observation: dict[str, Any] | None = None,
    camera_name: str = "agentview",
    rim_band_abs_m: Any = (0.040, 0.056),
    work_area: Any = ((0.40, 1.00), (-0.40, 0.40)),
    min_scene_inliers: int = 250,
    height_range_m: Any = (0.035, 0.070),
    footprint_range_m: Any = (0.075, 0.15),
    rim_band_m: float = 0.010,
    rim_radius_range_m: Any = (0.040, 0.062),
    tol_m: float = 0.003,
) -> Output:
    p0, n = _vec(plane_point), _vec(plane_normal)
    n /= np.linalg.norm(n)
    blob = _from_blob(cloud, p0, n, height_range_m, footprint_range_m, rim_band_m, rim_radius_range_m, tol_m)
    if blob["route"] == "found" or observation is None:
        return blob
    rim = _scene_rim_points(observation, camera_name, p0, n, rim_band_abs_m, work_area)
    if len(rim) < min_scene_inliers:
        return _none(f"{blob['evidence']}; scene search: only {len(rim)} rim-band points")
    fit = _ransac_circle(rim[:, :2], rim_radius_range_m[0], rim_radius_range_m[1], tol_m, iters=1500)
    if fit is None or int(fit[2].sum()) < min_scene_inliers:
        return _none(f"{blob['evidence']}; scene search: no rim circle with {min_scene_inliers}+ inliers")
    c, r, inl = fit
    out = _result(c, r, rim[inl], p0, n)
    out["evidence"] = (f"{blob['evidence']}; scene search: rim circle r={r * 1000:.1f} mm from {int(inl.sum())}/"
                       f"{len(rim)} rim-band points, centre ({c[0]:.3f}, {c[1]:.3f})")
    return out


def _result(c: np.ndarray, r: float, rim_inliers: np.ndarray, p0: np.ndarray, n: np.ndarray) -> Output:
    support_z = float(p0[2] - (n[0] * (c[0] - p0[0]) + n[1] * (c[1] - p0[1])) / n[2])
    rim_z = float(np.median(rim_inliers[:, 2]))
    center = np.array([c[0], c[1], 0.5 * (rim_z + support_z)])
    obb = {"center": _v3(center), "extent": _v3(np.array([r, r, 0.5 * (rim_z - support_z)])),
           "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}
    return {"route": "found", "center": _v3(center), "rim_z": rim_z, "rim_radius_m": float(r), "support_z": support_z,
            "obb": obb, "evidence": ""}


def _from_blob(cloud: Any, p0: np.ndarray, n: np.ndarray, height_range_m: Any, footprint_range_m: Any,
               rim_band_m: float, rim_radius_range_m: Any, tol_m: float) -> Output:
    pts = np.asarray((cloud or {}).get("points", np.zeros((0, 3))), dtype=np.float64).reshape(-1, 3)
    if len(pts) < 50:
        return _none(f"only {len(pts)} points in the blob")
    h = (pts - p0) @ n
    top = float(np.percentile(h, 98))
    lo, hi = np.percentile(pts[:, :2], 1, axis=0), np.percentile(pts[:, :2], 99, axis=0)
    ext = hi - lo
    if not (height_range_m[0] <= top <= height_range_m[1]):
        return _none(f"blob is {top * 1000:.0f} mm tall, not a bowl's {height_range_m}")
    if not (footprint_range_m[0] <= ext.min() and ext.max() <= footprint_range_m[1]):
        return _none(f"blob footprint {ext.round(3).tolist()} m is not a bowl's {footprint_range_m}")
    rim = pts[h >= top - rim_band_m]
    if len(rim) < 20:
        return _none(f"only {len(rim)} rim points")
    fit = _ransac_circle(rim[:, :2], rim_radius_range_m[0], rim_radius_range_m[1], tol_m)
    if fit is None:
        return _none("no rim circle within the radius bounds")
    c, r, inl = fit
    out = _result(c, r, rim[inl], p0, n)
    out["evidence"] = (f"blob {len(pts)} pts, {top * 1000:.0f} mm tall; rim circle r={r * 1000:.1f} mm from "
                       f"{int(inl.sum())}/{len(rim)} rim points, centre ({c[0]:.3f}, {c[1]:.3f})")
    return out


def _none(why: str) -> Output:
    return {"route": "not_found", "center": {"x": 0.0, "y": 0.0, "z": 0.0}, "rim_z": 0.0, "rim_radius_m": 0.0,
            "support_z": 0.0, "obb": {}, "evidence": why}
