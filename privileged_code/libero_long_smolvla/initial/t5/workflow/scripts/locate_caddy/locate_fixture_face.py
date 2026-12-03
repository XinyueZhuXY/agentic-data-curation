"""Find the front face of a fixture (a box, cabinet, panel, machine front) in one camera's depth, and place named
features on it at known offsets.

The face is the largest roughly vertical plane inside a work volume whose outward normal points toward the
viewer side (``facing``). It is fitted by RANSAC over planes whose normal stays within ``max_dev_deg`` of
``facing``, refined on its inliers, and (``upright``) levelled, since a fixture standing on a table has a
vertical front. Its extent along the face gives the centre and width; points just behind the face and above its
top give the fixture's top height. Features (a lock, a button, a handle) are then placed in the face's own frame:
``right`` is the viewer's right when looking at the face, ``up`` is world up.

Depth is used only on the big flat face, which a fixed scene camera reads well even when small parts (chrome,
dark slots) do not; the features' exact positions should be refined by a close look (a wrist camera) when
millimetres matter - the offsets here are priors.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    face_center: dict[str, float]
    face_normal: dict[str, float]
    face_inward: dict[str, float]
    face_right: dict[str, float]
    face_up: dict[str, float]
    width_m: float
    face_bottom_z: float
    face_top_z: float
    top_z: float
    features: dict[str, dict[str, float]]
    inliers: int
    residual_mm: float
    evidence: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _v3(a: np.ndarray) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _camera(observation: dict[str, Any] | None, frame: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    if frame:
        return frame
    cams = (observation or {}).get("cameras") or []
    if isinstance(cams, dict):
        cams = [dict(v, name=k) for k, v in cams.items()]
    return next((c for c in cams if c.get("name") == name), None)


def _pose_matrix(cam: dict[str, Any]) -> np.ndarray:
    """Camera-to-world (OpenCV axes) from pose_mat, a {position, rotation} pose, or [x y z qw qx qy qz]."""
    if cam.get("pose_mat") is not None:
        return np.asarray(cam["pose_mat"], dtype=np.float64)
    p = cam["pose"]
    m = np.eye(4)
    if isinstance(p, dict):
        r, t = p["rotation"], p["position"]
        m[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
        m[:3, 3] = [t["x"], t["y"], t["z"]]
    else:
        p = np.asarray(p, dtype=np.float64).reshape(-1)
        m[:3, :3] = Rotation.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()
        m[:3, 3] = p[:3]
    return m


def _intrinsics(cam: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    """K for the delivered image: a matrix reported for the sensor's native size (principal point far from the
    image centre) is scaled to the delivered frame."""
    k = np.asarray(cam["intrinsics"], dtype=np.float64).copy()
    h, w = shape
    if abs(k[0, 2] - w / 2) < 0.15 * w and abs(k[1, 2] - h / 2) < 0.15 * h:
        return k
    sx, sy = w / (2.0 * k[0, 2]), h / (2.0 * k[1, 2])
    k[0, :] *= sx
    k[1, :] *= sy
    return k


def world_points(cam: dict[str, Any], zmax: float = 2.5, stride: int = 1) -> np.ndarray:
    depth = np.asarray(cam["depth"], dtype=np.float64)[::stride, ::stride]
    k = _intrinsics(cam, np.asarray(cam["depth"]).shape)
    vs, us = np.nonzero(np.isfinite(depth) & (depth > 0.05) & (depth < zmax))
    z = depth[vs, us]
    us, vs = us * stride, vs * stride
    p = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=1)
    m = _pose_matrix(cam)
    return p @ m[:3, :3].T + m[:3, 3]


def fit_vertical_face(P: np.ndarray, facing: np.ndarray, rng: np.random.Generator, iters: int = 300,
                      tol: float = 0.006, max_dev_deg: float = 25.0, up: np.ndarray = np.array([0.0, 0.0, 1.0])):
    """RANSAC plane whose normal is within max_dev_deg of ``facing`` (sign fixed to point along it); returns
    (point, outward normal, inlier mask) of the plane with the most inliers, refined by SVD."""
    best = None
    cos_max = np.cos(np.radians(max_dev_deg))
    n_pts = len(P)
    if n_pts < 3:
        return None
    for _ in range(iters):
        a, b, c = P[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if n @ facing < 0:
            n = -n
        if n @ facing < cos_max:
            continue
        inl = np.abs((P - a) @ n) < tol
        cnt = int(inl.sum())
        if best is None or cnt > best[0]:
            best = (cnt, a, n, inl)
    if best is None:
        return None
    _, _, n, inl = best
    Q = P[inl]
    c = Q.mean(axis=0)
    n2 = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
    if n2 @ facing < 0:
        n2 = -n2
    inl = np.abs((P - c) @ n2) < tol
    return c, n2, inl


def run(
    ctx: NodeContext,
    observation: dict[str, Any] | None = None,
    camera_name: str = "zed_left",
    frame: dict[str, Any] | None = None,
    work_volume: Any = None,
    facing: Any = (-1.0, 0.0, 0.0),
    max_dev_deg: float = 25.0,
    upright: bool = True,
    plane_tol_m: float = 0.006,
    width_range_m: Any = None,
    features: Any = None,
    min_points: int = 2000,
    seed: int = 0,
) -> Output:
    """Find the fixture's front face; place ``features`` on it.

    work_volume: ((x0, x1), (y0, y1), (z0, z1)) in world metres - only points inside are considered (keep the
        table, the walls and the robots out of it). None: all points within 2.5 m of the camera.
    facing: the direction the face's outward normal points (toward the robots / the camera side).
    width_range_m: (min, max) accepted face width; outside it the face is rejected (not_found).
    features: {name: {"right": m, "up": m, "z": m (absolute height, instead of "up"), "out": m}} - offsets in the
        face frame from the face centre: right = viewer's right looking at the face, up = world up, out = along
        the outward normal (proud of the face).
    """
    if ctx is not None and observation is None and frame is None:
        observation = ctx.tool("robot.get_observation")
    cam = _camera(observation, frame, camera_name)
    if cam is None or cam.get("depth") is None:
        return _none(f"no depth from camera {camera_name!r}")
    P = world_points(cam)
    if work_volume is not None:
        (x0, x1), (y0, y1), (z0, z1) = work_volume
        P = P[(P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > z0) & (P[:, 2] < z1)]
    if len(P) < min_points:
        return _none(f"{len(P)} depth points in the work volume (need {min_points})")
    up = np.array([0.0, 0.0, 1.0])
    f = _vec(facing)
    f = f / np.linalg.norm(f)
    rng = np.random.default_rng(seed)
    sub = P[:: max(1, len(P) // 30000)]
    fit = fit_vertical_face(sub, f, rng, tol=plane_tol_m, max_dev_deg=max_dev_deg)
    if fit is None:
        return _none(f"no plane facing {np.round(f, 2).tolist()} within {max_dev_deg} deg")
    c, n, _ = fit
    if upright:
        n = n - (n @ up) * up
        n /= np.linalg.norm(n)
    inl = np.abs((P - c) @ n) < plane_tol_m
    I = P[inl]
    right = np.cross(-n, up)                       # the viewer's right, looking at the face (along -n)
    right /= np.linalg.norm(right)
    face_up = np.cross(right, -n) if not upright else up
    s = (I - c) @ right
    lo, hi = np.percentile(s, [1, 99])
    zs = I[:, 2]
    zlo, zhi = float(np.percentile(zs, 1)), float(np.percentile(zs, 99.5))
    center = c + 0.5 * (lo + hi) * right
    center = center - ((center - c) @ n) * n
    center[2] = 0.5 * (zlo + zhi)
    width = float(hi - lo)
    if width_range_m is not None and not (width_range_m[0] <= width <= width_range_m[1]):
        return _none(f"face width {1000 * width:.0f} mm outside {np.round(1000 * np.asarray(width_range_m)).tolist()} mm")
    # the fixture's top: points just behind the face, within its width, above the face's top rows
    rel = P - center
    a_, b_ = rel @ (-n), rel @ right
    mt = (a_ > 0.01) & (a_ < 0.5) & (np.abs(b_) < 0.45 * width) & (P[:, 2] > zhi - 0.03) & (P[:, 2] < zhi + 0.3)
    top = float(np.percentile(P[mt, 2], 95)) if mt.sum() > 200 else zhi
    resid = float(np.median(np.abs((I - c) @ n))) * 1000
    feats = {}
    for name, off in (features or {}).items():
        off = dict(off)
        p = center + float(off.get("right", 0.0)) * right + float(off.get("out", 0.0)) * n
        if "z" in off:
            p[2] = float(off["z"])
        else:
            p = p + float(off.get("up", 0.0)) * face_up
        feats[name] = _v3(p)
    yaw = float((np.degrees(np.arctan2(n[1], n[0]) - np.arctan2(f[1], f[0])) + 180.0) % 360.0 - 180.0)
    ev = (f"face {1000 * width:.0f} mm wide, z {zlo:.3f}-{zhi:.3f} m, centre {np.round(center, 3).tolist()}, normal "
          f"{np.round(n, 3).tolist()} ({yaw:+.1f} deg from facing), {len(I)} inliers, residual {resid:.1f} mm, top {top:.3f} m")
    return {"route": "found", "face_center": _v3(center), "face_normal": _v3(n), "face_inward": _v3(-n),
            "face_right": _v3(right), "face_up": _v3(face_up), "width_m": width, "face_bottom_z": zlo,
            "face_top_z": zhi, "top_z": top, "features": feats, "inliers": int(len(I)), "residual_mm": resid,
            "evidence": ev}


def _none(why: str) -> Output:
    z = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {"route": "not_found", "face_center": z, "face_normal": z, "face_inward": z, "face_right": z,
            "face_up": z, "width_m": 0.0, "face_bottom_z": 0.0, "face_top_z": 0.0, "top_z": 0.0, "features": {},
            "inliers": 0, "residual_mm": 0.0, "evidence": why}
