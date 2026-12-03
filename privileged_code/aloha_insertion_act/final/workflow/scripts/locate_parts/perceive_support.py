"""Find the support surface (table, mat, bench) in one camera's depth.

The fit is seeded from the LOWEST STRONG PEAK of the point heights - the
surface everything rests on, not the lowest points (stray depth below the
table) and not a big flat object top above it - then refined by an iterated
trimmed SVD plane fit and checked against a maximum tilt. With
``known_height`` the camera pose is also corrected so its view of the surface
lands on the known plane (two tilts and the height; a plane cannot tell the
yaw or the sideways shift).
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    plane_point: dict[str, float]
    plane_normal: dict[str, float]
    height: float
    tilt_deg: float
    inlier_fraction: float
    residual_mm: float
    corrected_camera_pose: dict[str, Any]
    correction_mm: float
    correction_deg: float
    evidence: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _v3(a: np.ndarray) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    mat[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return mat


def _matrix_pose(mat: np.ndarray) -> dict[str, Any]:
    x, y, z, w = Rotation.from_matrix(mat[:3, :3]).as_quat()
    return {"position": _v3(mat[:3, 3]), "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def _frame(observation: dict[str, Any] | None, frame: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    if frame:
        return frame
    cameras = (observation or {}).get("cameras") or []
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    return next((c for c in cameras if c.get("name") == name), None)


def frame_points(frame: dict[str, Any], stride: int = 2) -> np.ndarray:
    """World points of the valid depth pixels (every ``stride``-th pixel)."""
    depth = np.asarray(frame["depth"], dtype=np.float64)[::stride, ::stride]
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    vs, us = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[vs, us]
    us, vs = us * stride, vs * stride
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=1)
    m = _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3]


def fit_support_plane(points: np.ndarray, up: np.ndarray, inlier_m: float = 0.004,
                      bin_m: float = 0.002, peak_share: float = 0.3, iterations: int = 6
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(point on plane, unit normal toward ``up``, inlier mask) or None."""
    if len(points) < 30:
        return None
    h = points @ up
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    if hi - lo < bin_m:
        seed = float(np.median(h))
    else:
        counts, edges = np.histogram(h, bins=max(3, int((hi - lo) / bin_m)), range=(lo, hi))
        smooth = uniform_filter1d(counts.astype(float), 3)
        strong = np.nonzero(smooth >= peak_share * smooth.max())[0]
        # the lowest strong peak: walk up from the first strong bin to its local maximum
        i = int(strong[0])
        while i + 1 < len(smooth) and smooth[i + 1] >= smooth[i]:
            i += 1
        seed = 0.5 * (edges[i] + edges[i + 1])
    band = max(0.015, 4 * inlier_m)
    sel = np.abs(h - seed) < band
    n = up.copy()
    p0 = points[sel].mean(axis=0) if sel.any() else None
    for _ in range(iterations):
        if sel.sum() < 30:
            return None
        p0 = points[sel].mean(axis=0)
        _, _, vt = np.linalg.svd(points[sel] - p0, full_matrices=False)
        n = vt[2] if vt[2] @ up > 0 else -vt[2]
        r = (points - p0) @ n
        mad = 1.4826 * np.median(np.abs(r[sel]))
        thr = max(inlier_m, 2.5 * mad)
        new = np.abs(r) < thr
        if np.array_equal(new, sel):
            break
        sel = new
    return p0, n, sel


def run(
    ctx: NodeContext,
    camera_name: str = "",
    observation: dict[str, Any] | None = None,
    cameras: Any = None,
    frame: dict[str, Any] | None = None,
    up: Any = (0.0, 0.0, 1.0),
    roi_center: Any = None,
    roi_radius_m: float = 0.0,
    max_tilt_deg: float = 20.0,
    inlier_m: float = 0.004,
    min_inlier_fraction: float = 0.15,
    known_height: float | None = None,
    known_plane_point: Any = None,
    known_plane_normal: Any = None,
    stride: int = 2,
) -> Output:
    if cameras is not None and observation is None:
        observation = {"cameras": cameras}  # workflow adaptation: camera list from the observe node
    cam = _frame(observation, frame, camera_name)
    if cam is None:
        return _none(f"no camera frame named {camera_name!r}")
    up_v = _vec(up)
    up_v /= np.linalg.norm(up_v)
    pts = frame_points(cam, max(1, int(stride)))
    if roi_center is not None and roi_radius_m > 0:
        c = _vec(roi_center)
        d = pts - c
        d -= np.outer(d @ up_v, up_v)
        pts = pts[np.linalg.norm(d, axis=1) < roi_radius_m]
    fit = fit_support_plane(pts, up_v, inlier_m)
    if fit is None:
        return _none(f"too few depth points ({len(pts)}) to fit a support plane")
    p0, n, inl = fit
    tilt = float(np.degrees(np.arccos(np.clip(n @ up_v, -1.0, 1.0))))
    frac = float(inl.mean())
    resid = float(np.sqrt(np.mean(((pts[inl] - p0) @ n) ** 2)) * 1000.0)
    ref = _vec(roi_center) if roi_center is not None else p0
    # the plane's height under ref: where the line ref + t*up meets the plane
    t = -((ref - p0) @ n) / (n @ up_v)
    height = float((ref + t * up_v) @ up_v)
    out: Output = {
        "route": "found", "plane_point": _v3(p0), "plane_normal": _v3(n), "height": height,
        "tilt_deg": tilt, "inlier_fraction": frac, "residual_mm": resid,
        "corrected_camera_pose": cam["pose"], "correction_mm": 0.0, "correction_deg": 0.0,
        "evidence": (f"support at {height:.4f} m, tilt {tilt:.1f} deg, {frac:.0%} of points within "
                     f"the plane, residual {resid:.1f} mm"),
    }
    if tilt > max_tilt_deg or frac < min_inlier_fraction:
        out["route"] = "not_found"
        out["evidence"] = ("rejected: " + out["evidence"] +
                           f" (limits: tilt <= {max_tilt_deg} deg, inliers >= {min_inlier_fraction:.0%})")
        return out
    if known_plane_point is not None and known_plane_normal is not None:
        q_k, n_k = _vec(known_plane_point), _vec(known_plane_normal)
        n_k /= np.linalg.norm(n_k)
        if n_k @ up_v < 0:
            n_k = -n_k
    elif known_height is not None:
        q_k, n_k = float(known_height) * up_v, up_v
    else:
        return out
    # rotate the measured plane onto the true one about the measured centroid, then shift along the true normal
    axis = np.cross(n, n_k)
    ang = float(np.arcsin(np.clip(np.linalg.norm(axis), 0.0, 1.0)))
    rot = Rotation.from_rotvec(axis / np.linalg.norm(axis) * ang).as_matrix() if ang > 1e-9 else np.eye(3)
    gap = float((p0 - q_k) @ n_k)
    corr = np.eye(4)
    corr[:3, :3] = rot
    corr[:3, 3] = p0 - rot @ p0 - gap * n_k
    out["corrected_camera_pose"] = _matrix_pose(corr @ _pose_matrix(cam["pose"]))
    out["correction_mm"] = abs(gap) * 1000.0
    out["correction_deg"] = float(np.degrees(ang))
    out["evidence"] += (f"; camera corrected by {out['correction_mm']:.1f} mm and "
                        f"{out['correction_deg']:.2f} deg onto the known surface")
    return out


def _none(why: str) -> Output:
    zero = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {"route": "not_found", "plane_point": zero, "plane_normal": {"x": 0.0, "y": 0.0, "z": 1.0},
            "height": float("nan"), "tilt_deg": float("nan"), "inlier_fraction": 0.0,
            "residual_mm": float("nan"), "corrected_camera_pose": {}, "correction_mm": 0.0,
            "correction_deg": 0.0, "evidence": why}
