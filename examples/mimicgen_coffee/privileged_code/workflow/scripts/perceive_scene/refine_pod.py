"""Turn the height-band pod blobs into a precise pod axis and top.

``perceive_by_height`` (one node per scene camera) finds the pod as the blob
standing above the fitted table; its box is only a coarse location - a
one-sided view's footprint leans toward the camera, and a pod near the edge
of a view is cut off. The pod is a slightly tapered cylinder whose wall
radius grows linearly with height above its base (model geometry, measured
r(h) = r0 + taper * h). So the side-wall points of every view near the coarse
location (excluding pixels on the image border, which belong to a cut-off
silhouette) are fitted with a circle centre under that KNOWN radius profile -
a partial arc with a known radius pins the axis to about a millimetre. The
top is the high percentile of the points above the axis.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

POD_RADIUS = 0.0245        # widest (top) radius, model geometry
WALL_R0 = 0.0202           # wall radius at the pod's base
WALL_TAPER = 0.05          # radius growth per metre of height


class Output(TypedDict):
    pod_obb: dict
    pod_top: dict
    pod_height_m: float


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _world(cam: dict[str, Any]) -> np.ndarray:
    d = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pc = np.stack([(u - k[0, 2]) * d / k[0, 0], (v - k[1, 2]) * d / k[1, 1], d], axis=-1)
    q, t = cam["pose"]["rotation"], cam["pose"]["position"]
    rm = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    return pc @ rm.T + np.array([t["x"], t["y"], t["z"]])


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    views: list[dict[str, Any]],
    plane_point: Any,
    plane_normal: Any,
    camera_names: list[str] | None = None,
    search_radius_m: float = 0.045,
    wall_band_m: tuple = (0.006, 0.038),
    min_height_m: float = 0.035,
    max_height_m: float = 0.065,
) -> Output:
    found = [v for v in views if v and v.get("route") == "found"]
    if not found:
        raise RuntimeError("refine_pod: no camera found a pod-sized blob above the table")
    coarse = np.mean([[float(v["obb"]["center"]["x"]), float(v["obb"]["center"]["y"])] for v in found], axis=0)
    p0, n = _vec(plane_point), _vec(plane_normal)
    n /= np.linalg.norm(n)
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    wall, high = [], []
    for cam in cams:
        if cam.get("name") not in (camera_names or ["agentview", "frontview"]):
            continue
        w = _world(cam)
        valid = np.isfinite(w).all(axis=-1) & (np.asarray(cam["depth"]) > 0)
        valid[:2] = valid[-2:] = False
        valid[:, :2] = valid[:, -2:] = False          # border pixels: a cut-off silhouette, not the wall
        h = (w - p0) @ n
        near = valid & (np.hypot(w[..., 0] - coarse[0], w[..., 1] - coarse[1]) < search_radius_m)
        wall.append(np.c_[w[near & (h > wall_band_m[0]) & (h < wall_band_m[1])],
                          h[near & (h > wall_band_m[0]) & (h < wall_band_m[1])]])
        high.append(np.c_[w[near & (h > wall_band_m[1]) & (h < 0.08)], h[near & (h > wall_band_m[1]) & (h < 0.08)]])
    wp = np.concatenate(wall) if wall else np.zeros((0, 4))
    if len(wp) < 60:
        raise RuntimeError(f"refine_pod: only {len(wp)} pod wall points near {coarse.round(3).tolist()}")
    r_of = WALL_R0 + WALL_TAPER * wp[:, 3]

    def res(c: np.ndarray) -> np.ndarray:
        return np.hypot(wp[:, 0] - c[0], wp[:, 1] - c[1]) - r_of

    first = least_squares(res, coarse, loss="linear")               # smooth basin from the blob's coarse centre
    sol = least_squares(res, first.x, loss="soft_l1", f_scale=0.0005)
    cx, cy = (float(v) for v in sol.x)
    fit_mm = float(np.median(np.abs(res(sol.x)))) * 1000
    hp = np.concatenate(high) if high else np.zeros((0, 4))
    hp = hp[np.hypot(hp[:, 0] - cx, hp[:, 1] - cy) < POD_RADIUS + 0.002] if len(hp) else hp
    if len(hp) < 30:
        raise RuntimeError(f"refine_pod: pod top not seen ({len(hp)} points above the wall band)")
    height = float(np.percentile(hp[:, 3], 99))
    if not min_height_m <= height <= max_height_m or fit_mm > 1.5 or np.hypot(*(sol.x - coarse)) > 0.03:
        raise RuntimeError(f"refine_pod: not a pod (height={height * 1000:.1f} mm, wall fit residual "
                           f"{fit_mm:.2f} mm, axis {np.hypot(*(sol.x - coarse)) * 1000:.0f} mm from the blob)")
    base = np.array([cx, cy, 0.0])
    base[2] = p0[2] - ((base - p0) @ n - (base - p0)[2] * n[2]) / max(n[2], 1e-6)   # table height under the axis
    top_z = float(base[2] + height)
    pod_obb = {"center": {"x": cx, "y": cy, "z": float(base[2] + 0.5 * height)},
               "extent": {"x": POD_RADIUS, "y": POD_RADIUS, "z": 0.5 * height},
               "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}
    out: Output = {"pod_obb": pod_obb, "pod_top": {"x": cx, "y": cy, "z": top_z}, "pod_height_m": height}
    logger.info("pod", extra={"data": {"top": out["pod_top"], "height_m": height, "n_wall": int(len(wp)),
                                       "wall_fit_mm": round(fit_mm, 3), "views_found": len(found),
                                       "coarse_to_fit_mm": round(float(np.hypot(*(sol.x - coarse))) * 1000, 1)}})
    return out
