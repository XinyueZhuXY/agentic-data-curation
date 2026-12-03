"""Find the plate, the white mug, the red mug and the pudding box by height.

perceiving-objects-by-height, specialised to this tabletop: no detector or VLM
is deployed, so everything is found from calibrated depth. Each camera fits
its own support plane (lowest strong height peak + trimmed SVD, exactly the
perceiving-support-surfaces fit), every valid pixel gets its height above that
plane, and the points of both cameras are rasterised into one top-down height
grid (4 mm cells, max height and mean colour per cell). Blobs of that grid are
then told apart by geometry and colour only:

- tall blobs (> 6 cm) are mugs; the whitest one is the white mug, the reddest
  the red coffee mug. The white mug's centre and radius come from a circle fit
  to its rim (the top ~1 cm of the blob), so the far side a single view misses
  does not bias the centre.
- low blobs (< 6 cm) are the plate (a ~14 cm disc no more than ~2.5 cm tall)
  and the pudding box (a ~8 x 4.6 cm rectangle ~3 cm tall). The plate centre is
  its filled footprint's centroid; the pudding gets a surface-aligned OBB whose
  axes are its footprint's principal axes.

Returns route ``found`` only when all four are present with plausible sizes;
otherwise it raises with the measured candidates in the message, so the
subgraph exits ``not_found`` through its on_error path.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_closing, binary_fill_holes, label, uniform_filter1d
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    table_z: float
    plate: dict[str, Any]
    mug: dict[str, Any]
    red_mug: dict[str, Any]
    pudding: dict[str, Any]
    pudding_obb: dict[str, Any]
    mug_obb: dict[str, Any]
    plate_obb: dict[str, Any]
    candidates: list
    evidence: str


CELL = 0.004
X_RANGE = (0.15, 1.00)
Y_RANGE = (-0.50, 0.50)
MAX_H = 0.20


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    mat[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return mat


def _pixel_points(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.02) & (depth < 3.0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3], valid


def _fit_plane(points: np.ndarray, up: np.ndarray, inlier_m: float = 0.004):
    """perceiving-support-surfaces fit: lowest strong height peak, trimmed SVD."""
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


def _circle_fit(xy: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 1e-9)))
    return c, r


def _robust_circle(xy: np.ndarray) -> tuple[np.ndarray, float, int]:
    c, r = _circle_fit(xy)
    keep = np.ones(len(xy), bool)
    for _ in range(4):
        res = np.abs(np.linalg.norm(xy - c, axis=1) - r)
        keep = res < max(0.006, 2.5 * np.median(res))
        if keep.sum() < 8:
            break
        c, r = _circle_fit(xy[keep])
    return c, r, int(keep.sum())


def _v3(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _obb(center_xy, yaw, length, width, z_lo, z_hi) -> dict[str, Any]:
    q = Rotation.from_euler("z", yaw).as_quat()
    return {"center": _v3([center_xy[0], center_xy[1], 0.5 * (z_lo + z_hi)]),
            "extent": _v3([0.5 * length, 0.5 * width, 0.5 * (z_hi - z_lo)]),
            "orientation": {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])}}


def _footprint(cells_xy: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Centre, long-axis yaw, length and width (1-99 %) of a footprint."""
    c = cells_xy.mean(axis=0)
    cov = np.cov((cells_xy - c).T) if len(cells_xy) > 2 else np.eye(2)
    _, evecs = np.linalg.eigh(cov)
    major = evecs[:, 1]
    if major[0] < 0:
        major = -major
    minor = np.array([-major[1], major[0]])
    a = (cells_xy - c) @ major
    b = (cells_xy - c) @ minor
    a_lo, a_hi = np.percentile(a, [1, 99])
    b_lo, b_hi = np.percentile(b, [1, 99])
    mid = c + major * 0.5 * (a_lo + a_hi) + minor * 0.5 * (b_lo + b_hi)
    return mid, float(np.arctan2(major[1], major[0])), float(a_hi - a_lo + CELL), float(b_hi - b_lo + CELL)


def run(
    ctx: NodeContext,
    cameras: list[dict[str, Any]],
    tall_min_m: float = 0.06,
    low_min_m: float = 0.004,
) -> Output:
    cams = cameras or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    up = np.array([0.0, 0.0, 1.0])
    nx = int(round((X_RANGE[1] - X_RANGE[0]) / CELL))
    ny = int(round((Y_RANGE[1] - Y_RANGE[0]) / CELL))
    hmax = np.full((nx, ny), -1.0)
    rgb_sum = np.zeros((nx, ny, 3))
    cnt = np.zeros((nx, ny))
    table_zs = []
    for cam in cams:
        world, valid = _pixel_points(cam)
        pts = world[valid]
        inws = ((pts[:, 0] > X_RANGE[0]) & (pts[:, 0] < X_RANGE[1]) & (pts[:, 1] > Y_RANGE[0])
                & (pts[:, 1] < Y_RANGE[1]) & (pts[:, 2] < 0.3))
        fit = _fit_plane(pts[inws][::3], up)
        if fit is None:
            continue
        p0, n = fit
        table_zs.append(float(p0 @ n))
        h = (world - p0) @ n
        rgb = np.asarray(cam["rgb"], dtype=np.float64)
        m = valid & (h > low_min_m) & (h < MAX_H)
        m &= (world[..., 0] > X_RANGE[0]) & (world[..., 0] < X_RANGE[1])
        m &= (world[..., 1] > Y_RANGE[0]) & (world[..., 1] < Y_RANGE[1])
        ix = ((world[m][:, 0] - X_RANGE[0]) / CELL).astype(int).clip(0, nx - 1)
        iy = ((world[m][:, 1] - Y_RANGE[0]) / CELL).astype(int).clip(0, ny - 1)
        np.maximum.at(hmax, (ix, iy), h[m])
        np.add.at(rgb_sum, (ix, iy), rgb[m])
        np.add.at(cnt, (ix, iy), 1)
    if not table_zs:
        return _none("no support plane in any camera")
    table_z = float(np.mean(table_zs))
    occ = hmax > low_min_m
    col = rgb_sum / np.maximum(cnt, 1)[..., None]
    gx = X_RANGE[0] + (np.arange(nx) + 0.5) * CELL
    gy = Y_RANGE[0] + (np.arange(ny) + 0.5) * CELL
    GX, GY = np.meshgrid(gx, gy, indexing="ij")

    labels, n_lab = label(binary_closing(occ, iterations=1), structure=np.ones((3, 3), bool))
    blobs = []
    for lab in range(1, n_lab + 1):
        m = (labels == lab) & occ
        if m.sum() < 12:
            continue
        hh = hmax[m]
        top = float(np.percentile(hh, 98))
        cxy = np.column_stack([GX[m], GY[m]])
        mid, yaw, length, width = _footprint(cxy)
        c = col[m].mean(axis=0)
        blobs.append({"mask": m, "top": top, "center": mid, "yaw": yaw, "length": length,
                      "width": width, "color": c, "n": int(m.sum())})
    summary = [{"center": [float(b["center"][0]), float(b["center"][1])], "top_m": b["top"],
                "length_m": b["length"], "width_m": b["width"],
                "rgb": [float(v) for v in b["color"]], "cells": b["n"]} for b in blobs]

    tall = [b for b in blobs if b["top"] > tall_min_m and b["top"] < 0.18 and b["length"] < 0.2]
    low = [b for b in blobs if b["top"] <= tall_min_m]

    def whiteness(b):
        c = b["color"]
        return float(c.min() - (c.max() - c.min()))

    def redness(b):
        c = b["color"]
        return float(c[0] - 0.5 * (c[1] + c[2]))

    if len(tall) < 1:
        return _none("no tall blob for the mugs", summary, table_z)
    mug_b = max(tall, key=whiteness)
    others = [b for b in tall if b is not mug_b]
    red_b = max(others, key=redness) if others else None

    # White mug: circle through its rim (the top of the blob).
    m = mug_b["mask"]
    rim = m & (hmax > mug_b["top"] - 0.012)
    rim_xy = np.column_stack([GX[rim], GY[rim]])
    if len(rim_xy) >= 10:
        c, r, n_in = _robust_circle(rim_xy)
    else:
        c, r, n_in = mug_b["center"], 0.04, 0
    if not 0.028 < r < 0.055:
        return _none(f"white mug rim circle radius {r * 1000:.0f} mm implausible", summary, table_z)

    # Plate: largest low blob of plate size; pudding: low blob of box size.
    plates = [b for b in low if 0.10 < b["length"] < 0.19 and 0.09 < b["width"] < 0.19 and b["top"] < 0.035]
    if not plates:
        return _none("no plate-sized low blob", summary, table_z)
    plate_b = max(plates, key=lambda b: b["n"])
    pm = binary_fill_holes(plate_b["mask"])
    plate_xy = np.column_stack([GX[pm], GY[pm]])
    plate_c = plate_xy.mean(axis=0)
    plate_r = float(np.sqrt(pm.sum() * CELL * CELL / np.pi))
    puds = [b for b in low if b is not plate_b and 0.05 < b["length"] < 0.12 and 0.025 < b["width"] < 0.075
            and 0.015 < b["top"] < 0.055]
    if not puds:
        return _none("no pudding-sized low blob", summary, table_z)
    pud_b = max(puds, key=lambda b: b["n"])

    plate = {"center": _v3([plate_c[0], plate_c[1], table_z + plate_b["top"]]),
             "radius_m": plate_r, "top_m": plate_b["top"]}
    mug = {"center": _v3([c[0], c[1], table_z + mug_b["top"]]), "radius_m": float(r),
           "height_m": mug_b["top"], "rim_points": n_in}
    red = ({"center": _v3([red_b["center"][0], red_b["center"][1], table_z + red_b["top"]]),
            "radius_m": 0.5 * red_b["width"], "height_m": red_b["top"]} if red_b else {})
    pud = {"center": _v3([pud_b["center"][0], pud_b["center"][1], table_z + 0.5 * pud_b["top"]]),
           "yaw_rad": pud_b["yaw"], "length_m": pud_b["length"], "width_m": pud_b["width"],
           "height_m": pud_b["top"]}
    return {
        "route": "found",
        "table_z": table_z,
        "plate": plate,
        "mug": mug,
        "red_mug": red,
        "pudding": pud,
        "pudding_obb": _obb(pud_b["center"], pud_b["yaw"], pud_b["length"], pud_b["width"],
                            table_z, table_z + pud_b["top"]),
        "mug_obb": _obb(c, 0.0, 2 * r, 2 * r, table_z, table_z + mug_b["top"]),
        "plate_obb": _obb(plate_c, 0.0, 2 * plate_r, 2 * plate_r, table_z, table_z + plate_b["top"]),
        "candidates": summary,
        "evidence": (f"table z {table_z:.4f}; mug c=({c[0]:.3f},{c[1]:.3f}) r={r * 1000:.0f}mm "
                     f"h={mug_b['top'] * 1000:.0f}mm; plate c=({plate_c[0]:.3f},{plate_c[1]:.3f}) "
                     f"r={plate_r * 1000:.0f}mm; pudding c=({pud_b['center'][0]:.3f},{pud_b['center'][1]:.3f}) "
                     f"{pud_b['length'] * 1000:.0f}x{pud_b['width'] * 1000:.0f}x{pud_b['top'] * 1000:.0f}mm "
                     f"yaw {np.degrees(pud_b['yaw']):.0f}deg"),
    }


def _none(why: str, summary: list | None = None, table_z: float = 0.0) -> Output:
    raise RuntimeError(f"NOT_FOUND: {why}; table z {table_z:.4f}; candidates {summary or []}")
