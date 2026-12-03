"""Find objects by how far they stand above a support surface - no prompt.

Every valid depth pixel gets its height above the support plane; pixels in
``[min_height_m, max_height_m]`` (and, optionally, near ``color_rgb`` and
inside a horizontal disc) are grouped into connected blobs in the image. Each
blob gets a footprint fit on the surface: its long axis, length, width, top
height, a box sitting on the surface, and a profile along the long axis
(width and top height per slice) that shows where a handle, a head or a tip
is. One blob is chosen (largest, tallest or nearest a point) and returned in
the same mask / cloud / obb shapes ``perceiving-objects`` produces.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_fill_holes, binary_opening, label, uniform_filter1d
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    mask: Any
    cloud: dict[str, Any]
    obb: dict[str, Any]
    length_m: float
    width_m: float
    height_m: float
    yaw_deg: float
    n_candidates: int
    candidates: list
    profile: list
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


def _frame(observation: dict[str, Any] | None, frame: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    if frame:
        return frame
    cameras = (observation or {}).get("cameras") or []
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    return next((c for c in cameras if c.get("name") == name), None)


def _pixel_points(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """World point per pixel (H, W, 3) and the valid-depth mask (H, W)."""
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3], valid


def _fit_plane(points: np.ndarray, up: np.ndarray, inlier_m: float = 0.004) -> tuple[np.ndarray, np.ndarray] | None:
    """Same support fit as perceiving-support-surfaces (lowest strong height peak, trimmed SVD)."""
    if len(points) < 30:
        return None
    h = points @ up
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    if hi - lo < 0.002:
        seed = float(np.median(h))
    else:
        counts, edges = np.histogram(h, bins=max(3, int((hi - lo) / 0.002)), range=(lo, hi))
        smooth = uniform_filter1d(counts.astype(float), 3)
        i = int(np.nonzero(smooth >= 0.3 * smooth.max())[0][0])
        while i + 1 < len(smooth) and smooth[i + 1] >= smooth[i]:
            i += 1
        seed = 0.5 * (edges[i] + edges[i + 1])
    sel = np.abs(h - seed) < max(0.015, 4 * inlier_m)
    p0, n = None, up
    for _ in range(6):
        if sel.sum() < 30:
            return None
        p0 = points[sel].mean(axis=0)
        _, _, vt = np.linalg.svd(points[sel] - p0, full_matrices=False)
        n = vt[2] if vt[2] @ up > 0 else -vt[2]
        r = (points - p0) @ n
        new = np.abs(r) < max(inlier_m, 2.5 * 1.4826 * np.median(np.abs(r[sel])))
        if np.array_equal(new, sel):
            break
        sel = new
    return p0, n


def _describe(pts: np.ndarray, heights: np.ndarray, p0: np.ndarray, n: np.ndarray,
              bins: int) -> dict[str, Any]:
    """Footprint axes, size, box on the surface and the long-axis profile of one blob."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - (ref @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    uv = np.stack([(pts - p0) @ e1, (pts - p0) @ e2], axis=1)
    c2 = uv.mean(axis=0)
    cov = np.cov((uv - c2).T) if len(uv) > 2 else np.eye(2)
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, 1]
    world_major = major[0] * e1 + major[1] * e2
    if not -90.0 < np.degrees(np.arctan2(world_major[1], world_major[0])) <= 90.0:
        major = -major              # point the long axis so its reported yaw is in (-90, 90]
    minor = np.array([-major[1], major[0]])
    a = (uv - c2) @ major
    b = (uv - c2) @ minor
    a_lo, a_hi = np.percentile(a, [1, 99])
    b_lo, b_hi = np.percentile(b, [1, 99])
    top = float(np.percentile(heights, 98))
    mid = c2 + major * 0.5 * (a_lo + a_hi) + minor * 0.5 * (b_lo + b_hi)
    ax_major = major[0] * e1 + major[1] * e2
    ax_minor = minor[0] * e1 + minor[1] * e2
    if np.cross(ax_major, ax_minor) @ n < 0:
        ax_minor = -ax_minor
    center = p0 + mid[0] * e1 + mid[1] * e2 + 0.5 * top * n
    rot = Rotation.from_matrix(np.column_stack([ax_major, ax_minor, n]))
    x, y, z, w = rot.as_quat()
    yaw = float(np.degrees(np.arctan2(ax_major[1], ax_major[0])))
    profile = []
    edges = np.linspace(a_lo, a_hi, bins + 1)
    for i in range(bins):
        s = (a >= edges[i]) & (a < edges[i + 1] if i < bins - 1 else a <= edges[i + 1])
        if s.sum() >= 3:
            profile.append({"at_m": float(0.5 * (edges[i] + edges[i + 1])),
                            "width_m": float(np.percentile(b[s], 95) - np.percentile(b[s], 5)),
                            "top_m": float(np.percentile(heights[s], 95)), "n_points": int(s.sum())})
        else:
            profile.append({"at_m": float(0.5 * (edges[i] + edges[i + 1])), "width_m": 0.0,
                            "top_m": 0.0, "n_points": int(s.sum())})
    return {"center": center, "length": float(a_hi - a_lo), "width": float(b_hi - b_lo), "height": top,
            "yaw_deg": yaw, "axis": ax_major,
            "obb": {"center": _v3(center),
                    "extent": _v3(np.array([0.5 * (a_hi - a_lo), 0.5 * (b_hi - b_lo), 0.5 * top])),
                    "orientation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}},
            "profile": profile}


def run(
    ctx: NodeContext,
    camera_name: str = "",
    observation: dict[str, Any] | None = None,
    cameras: Any = None,
    frame: dict[str, Any] | None = None,
    plane_point: Any = None,
    plane_normal: Any = None,
    up: Any = (0.0, 0.0, 1.0),
    min_height_m: float = 0.003,
    max_height_m: float = 0.30,
    color_rgb: Any = None,
    color_tolerance: float = 60.0,
    roi_center: Any = None,
    roi_radius_m: float = 0.0,
    min_points: int = 30,
    max_footprint_m: float = 0.6,
    select: str = "largest",
    near: Any = None,
    profile_bins: int = 8,
    open_px: int = 1,
    fill_holes: bool = True,
) -> Output:
    if cameras is not None and observation is None:
        observation = {"cameras": cameras}  # workflow adaptation: camera list from the observe node
    cam = _frame(observation, frame, camera_name)
    if cam is None:
        return _none(f"no camera frame named {camera_name!r}", 0, [])
    world, valid = _pixel_points(cam)
    up_v = _vec(up)
    up_v /= np.linalg.norm(up_v)
    if plane_point is not None and plane_normal is not None:
        p0, n = _vec(plane_point), _vec(plane_normal)
        n /= np.linalg.norm(n)
        if n @ up_v < 0:
            n = -n
    else:
        fit = _fit_plane(world[valid][::4], up_v)
        if fit is None:
            return _none("no support surface: too few depth points to fit one", 0, [])
        p0, n = fit
    height = np.where(valid, (world - p0) @ n, np.nan)
    mask = valid & (height >= min_height_m) & (height <= max_height_m)
    if color_rgb is not None:
        rgb = np.asarray(cam["rgb"], dtype=np.float64)
        mask &= np.linalg.norm(rgb - np.asarray(color_rgb, dtype=np.float64), axis=-1) <= color_tolerance
    if roi_center is not None and roi_radius_m > 0:
        d = world - _vec(roi_center)
        d -= (d @ n)[..., None] * n
        mask &= np.linalg.norm(d, axis=-1) <= roi_radius_m
    if open_px > 0:
        mask = binary_opening(mask, iterations=int(open_px))
    labels, n_lab = label(mask, structure=np.ones((3, 3), dtype=bool))

    cands = []
    for lab in range(1, n_lab + 1):
        m = labels == lab
        if int(m.sum()) < int(min_points):
            continue
        d = _describe(world[m], height[m], p0, n, max(1, int(profile_bins)))
        if max(d["length"], d["width"]) > max_footprint_m:
            continue
        d["mask"] = m
        d["n_points"] = int(m.sum())
        cands.append(d)
    summary = [{"center": _v3(c["center"]), "length_m": c["length"], "width_m": c["width"],
                "height_m": c["height"], "yaw_deg": c["yaw_deg"], "n_points": c["n_points"]} for c in cands]
    if not cands:
        return _none(f"nothing between {min_height_m * 1000:.0f} and {max_height_m * 1000:.0f} mm above the "
                     f"surface passed the gates ({n_lab} blob(s) before size gates)", 0, summary)
    if select == "tallest":
        best = max(cands, key=lambda c: c["height"])
    elif select == "nearest" and near is not None:
        q = _vec(near)
        best = min(cands, key=lambda c: float(np.linalg.norm(c["center"] - q)))
    else:
        best = max(cands, key=lambda c: c["n_points"])
    pts = world[best["mask"]].astype(np.float32)
    if fill_holes:
        # dark or shiny patches inside the part read no depth; the returned mask covers them, the cloud does not
        best["mask"] = binary_fill_holes(best["mask"])
    cloud: dict[str, Any] = {"points": pts}
    rgb = np.asarray(cam["rgb"])
    if rgb.ndim == 3:
        cloud["colors"] = rgb[best["mask"]].astype(np.float32) / 255.0
    return {
        "route": "found", "mask": best["mask"], "cloud": cloud, "obb": best["obb"],
        "length_m": best["length"], "width_m": best["width"], "height_m": best["height"],
        "yaw_deg": best["yaw_deg"], "n_candidates": len(cands), "candidates": summary,
        "profile": best["profile"],
        "evidence": (f"{len(cands)} candidate(s); chose the {select} one: {best['length'] * 1000:.0f} x "
                     f"{best['width'] * 1000:.0f} mm footprint, {best['height'] * 1000:.0f} mm tall, long axis "
                     f"{best['yaw_deg']:.0f} deg, {best['n_points']} px"),
    }


def _none(why: str, n: int, summary: list) -> Output:
    return {"route": "not_found", "mask": None, "cloud": {"points": np.zeros((0, 3), np.float32)},
            "obb": {}, "length_m": 0.0, "width_m": 0.0, "height_m": 0.0, "yaw_deg": 0.0,
            "n_candidates": n, "candidates": summary, "profile": [], "evidence": why}
