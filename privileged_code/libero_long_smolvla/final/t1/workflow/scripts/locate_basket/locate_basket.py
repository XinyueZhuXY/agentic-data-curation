"""Locate the walled container (the basket) from one fixed camera's depth.

The basket is the only thing on the table taller than ``min_height_m``: every
depth pixel standing that high above the fitted support plane is grouped into
connected blobs and the biggest blob whose footprint is container-sized is the
basket. Its centre is the middle of the wall points' horizontal extent (1-99 %
in world x and y), not their centroid: a camera at the basket's side sees the
near wall's outer face and the far wall's inner face in very different
amounts, so a centroid is pulled toward the camera by centimetres while the
extremes of the rim are seen on every side.

Returns a world-aligned box (the basket does not turn between resets) whose
base sits on the surface and whose top is the rim, plus ``rim_z``.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_opening, label, uniform_filter1d
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    obb: dict[str, Any]
    rim_z: float
    surface_z: float
    plane_point: dict[str, float]
    plane_normal: dict[str, float]
    evidence: str


def _v3(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _camera(cameras: Any, name: str) -> dict[str, Any] | None:
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    return next((c for c in cameras or [] if c.get("name") == name), None)


def _pixel_points(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    rot, pos = frame["pose"]["rotation"], frame["pose"]["position"]
    r = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    return cam @ r.T + np.array([pos["x"], pos["y"], pos["z"]]), valid


def fit_plane(points: np.ndarray, up: np.ndarray, inlier_m: float = 0.004):
    """Lowest strong height peak + trimmed SVD (perceiving-support-surfaces' fit)."""
    if len(points) < 30:
        return None
    h = points @ up
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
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


def run(
    ctx: NodeContext,
    cameras: Any,
    camera_name: str = "agentview",
    min_height_m: float = 0.10,
    max_height_m: float = 0.25,
    min_points: int = 300,
    min_footprint_m: float = 0.10,
    max_footprint_m: float = 0.30,
) -> Output:
    cam = _camera(cameras, camera_name)
    if cam is None:
        raise RuntimeError(f"no camera named {camera_name!r}")
    world, valid = _pixel_points(cam)
    up = np.array([0.0, 0.0, 1.0])
    fit = fit_plane(world[valid][::4], up)
    if fit is None:
        raise RuntimeError("no support surface could be fitted")
    p0, n = fit
    height = np.where(valid, (world - p0) @ n, np.nan)
    mask = valid & (height >= min_height_m) & (height <= max_height_m)
    mask = binary_opening(mask, iterations=1)
    labels, n_lab = label(mask, structure=np.ones((3, 3), dtype=bool))
    best = None
    for lab in range(1, n_lab + 1):
        m = labels == lab
        if int(m.sum()) < min_points:
            continue
        pts = world[m]
        lo = np.percentile(pts[:, :2], 1, axis=0)
        hi = np.percentile(pts[:, :2], 99, axis=0)
        size = hi - lo
        if size.max() > max_footprint_m or size.max() < min_footprint_m:
            continue
        top = float(np.percentile(height[m], 99))
        if top > max_height_m - 0.01:
            continue  # runs out of the band: an arm or a carton reaching above it, not a rim
        if best is None or m.sum() > best[0]:
            best = (int(m.sum()), lo, hi, top)
    if best is None:
        raise RuntimeError(f"no container-sized blob {min_height_m:.2f}-{max_height_m:.2f} m above the surface "
                           f"({n_lab} blobs)")
    npx, lo, hi, top = best
    centre_xy = 0.5 * (lo + hi)
    surface_z = float(p0[2] + (n[0] * (p0[0] - centre_xy[0]) + n[1] * (p0[1] - centre_xy[1])) / n[2])
    rim_z = surface_z + top
    obb = {"center": _v3([centre_xy[0], centre_xy[1], surface_z + 0.5 * top]),
           "extent": _v3([0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1]), 0.5 * top]),
           "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}
    ev = (f"basket blob {npx} px: x {lo[0]:.3f}..{hi[0]:.3f} y {lo[1]:.3f}..{hi[1]:.3f}, rim {rim_z:.3f}, "
          f"surface {surface_z:.3f}")
    logger.info("[basket] " + ev, extra={"data": {"center": obb["center"], "rim_z": rim_z}})
    return {"route": "found", "obb": obb, "rim_z": rim_z, "surface_z": surface_z,
            "plane_point": _v3(p0), "plane_normal": _v3(n), "evidence": ev}
