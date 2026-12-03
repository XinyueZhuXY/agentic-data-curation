"""Locate the two standing bottles from the fixed cameras' depth - no prompt.

Specialises perceiving-objects-by-height for two upright cylinders: every
valid depth pixel of the fixed cameras (head, front) is lifted to the world,
kept when it stands between ``min_height_m`` and ``max_height_m`` above the
table inside the reachable table region, and binned on a 1 cm XY grid; the
two largest connected footprints are the bottles (left = smaller x). A camera
only sees the near half of a cylinder, so the centroid is biased toward the
camera; the axis is instead the least-squares circle through the body slice
(``body_band_m`` above the table) of both cameras' points. Returns each
bottle's axis point on the table, radius and top height.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import OrientedBoundingBox
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    left_obb: OrientedBoundingBox
    right_obb: OrientedBoundingBox
    left: dict
    right: dict
    evidence: str


def _obb(b: dict) -> OrientedBoundingBox:
    """Upright box around the bottle: centre on the axis at mid-height, half-extents r, r, h/2."""
    r, h = b["radius_m"], b["height_m"]
    return {"center": {"x": b["x"], "y": b["y"], "z": b["z"] + 0.5 * h},
            "extent": {"x": r, "y": r, "z": 0.5 * h},
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    mat[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return mat


def _world_points(frame: dict[str, Any]) -> np.ndarray:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    cam = np.stack([(us[valid] - k[0, 2]) * z / k[0, 0], (vs[valid] - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = np.asarray(frame["pose_mat"], dtype=np.float64) if frame.get("pose_mat") is not None else _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3]


def _fit_circle(xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic (Kasa) circle fit refined by a few Gauss-Newton steps."""
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 1e-8)))
    for _ in range(10):
        d = xy - c
        dist = np.linalg.norm(d, axis=1) + 1e-12
        res = dist - r
        jac = np.column_stack([-d[:, 0] / dist, -d[:, 1] / dist, -np.ones(len(xy))])
        step, *_ = np.linalg.lstsq(jac, -res, rcond=None)
        c = c + step[:2]
        r = float(r + step[2])
    return c, abs(r)


def run(
    ctx: NodeContext,
    cameras: list,
    camera_names: tuple = ("head_camera", "front_camera"),
    table_z: float = 0.74,
    min_height_m: float = 0.012,
    max_height_m: float = 0.32,
    region_x: tuple = (-0.38, 0.38),
    region_y: tuple = (-0.08, 0.36),
    body_band_m: tuple = (0.02, 0.10),
    cell_m: float = 0.01,
    min_cells: int = 6,
    radius_range_m: tuple = (0.018, 0.055),
) -> Output:
    frames = {c.get("name"): c for c in (cameras.values() if isinstance(cameras, dict) else cameras)}
    pts = []
    for name in camera_names:
        if name in frames:
            p = _world_points(frames[name])
            hgt = p[:, 2] - table_z
            keep = ((hgt >= min_height_m) & (hgt <= max_height_m) & (p[:, 0] >= region_x[0]) & (p[:, 0] <= region_x[1])
                    & (p[:, 1] >= region_y[0]) & (p[:, 1] <= region_y[1]))
            pts.append(p[keep])
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(pts) < 50:
        return {"route": "not_found", "left_obb": {}, "right_obb": {}, "left": {}, "right": {}, "evidence": f"only {len(pts)} points above the table"}
    ix = np.floor((pts[:, 0] - region_x[0]) / cell_m).astype(int)
    iy = np.floor((pts[:, 1] - region_y[0]) / cell_m).astype(int)
    grid = np.zeros((ix.max() + 2, iy.max() + 2), dtype=int)
    np.add.at(grid, (ix, iy), 1)
    labels, n = label(grid >= 2, structure=np.ones((3, 3), dtype=bool))
    lab_of_pt = labels[ix, iy]
    blobs = []
    for lab in range(1, n + 1):
        cells = int((labels == lab).sum())
        if cells < min_cells:
            continue
        sel = pts[lab_of_pt == lab]
        blobs.append((len(sel), sel))
    blobs.sort(key=lambda b: -b[0])
    if len(blobs) < 2:
        return {"route": "not_found", "left_obb": {}, "right_obb": {}, "left": {}, "right": {},
                "evidence": f"{len(blobs)} footprint(s) above the table, need 2"}
    found = []
    for count, sel in blobs[:2]:
        hgt = sel[:, 2] - table_z
        body = sel[(hgt >= body_band_m[0]) & (hgt <= body_band_m[1])]
        top = float(np.percentile(hgt, 99.5))
        method = "circle"
        if len(body) >= 30:
            c, r = _fit_circle(body[:, :2])
        else:
            c, r = sel[:, :2].mean(axis=0), 0.0
        centroid = body[:, :2].mean(axis=0) if len(body) else sel[:, :2].mean(axis=0)
        if not (radius_range_m[0] <= r <= radius_range_m[1]) or np.linalg.norm(c - centroid) > 0.06:
            # degenerate fit: push the visible-surface centroid away from the cameras by ~half a radius
            r = float(np.clip(0.5 * (np.percentile(body[:, 0], 98) - np.percentile(body[:, 0], 2)), *radius_range_m)) if len(body) else 0.03
            c = centroid + np.array([0.0, 0.6 * r])
            method = "centroid"
        found.append({"x": float(c[0]), "y": float(c[1]), "z": float(table_z), "radius_m": float(r),
                      "height_m": top, "n_points": int(count), "method": method,
                      "centroid": [float(centroid[0]), float(centroid[1])]})
    found.sort(key=lambda b: b["x"])
    left, right = found
    ev = (f"left bottle axis ({left['x']:.3f}, {left['y']:.3f}) r={left['radius_m'] * 1000:.0f} mm "
          f"h={left['height_m'] * 1000:.0f} mm [{left['method']}]; right ({right['x']:.3f}, {right['y']:.3f}) "
          f"r={right['radius_m'] * 1000:.0f} mm h={right['height_m'] * 1000:.0f} mm [{right['method']}]")
    log.info("bottles", extra={"data": {"left": left, "right": right, "blobs": len(blobs)}})
    route = "found" if left["x"] < 0.02 and right["x"] > -0.02 else "not_found"
    return {"route": route, "left_obb": _obb(left), "right_obb": _obb(right), "left": left, "right": right,
            "evidence": ev}
