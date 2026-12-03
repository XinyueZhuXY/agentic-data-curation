"""Find the two plates and the white / yellow-and-white mugs from one scene-camera RGB-D frame.

Promptless, after perceiving-objects-by-height: every depth pixel gets its height above
the fitted table plane; pixels standing 6-160 mm above it are grouped into footprint
clusters on a 5 mm top-down grid (objects that overlap in the image but not on the table
stay apart). Mugs are clustered first from what stands more than 40 mm above the table
(above any plate rim, so a mug standing on or touching a plate stays apart) and are the
70-170 mm tall clusters; plates are then clustered from the low points outside every mug's
footprint and are the low (top < 35 mm), wide ones. Each mug's centre and radius come from a circle fitted to its rim ring
(the top 12 mm), which the scene camera sees all the way round; each plate's from a circle
fitted to its raised rim, which still works when the plate is cut by the image edge.
Which mug is which is read from colour: the yellow-and-white mug has the most yellow
pixels, the red mug the most red ones, the white mug is the remaining (unsaturated) one.
Left / right plate is the side of the table as the scene camera shows it (-y / +y).

Every returned pose is in the connector frame and comes from the camera frame alone.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_dilation, label, uniform_filter1d
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    white_mug_obb: dict
    yellow_mug_obb: dict
    left_plate_obb: dict
    right_plate_obb: dict
    table_z: float
    summary: dict


def _frame(cameras: Any, name: str) -> dict | None:
    cams = cameras if isinstance(cameras, list) else list((cameras or {}).values())
    return next((c for c in cams if c.get("name") == name), None)


def _world(frame: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    r, p = frame["pose"]["rotation"], frame["pose"]["position"]
    rot = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    world = cam @ rot.T + np.array([p["x"], p["y"], p["z"]])
    return world, valid, np.asarray(frame["rgb"], dtype=np.float64)


def _fit_plane(points: np.ndarray, inlier_m: float = 0.003) -> tuple[np.ndarray, np.ndarray]:
    """Lowest strong height peak, then trimmed SVD (perceiving-support-surfaces' fit)."""
    up = np.array([0.0, 0.0, 1.0])
    h = points[:, 2]
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    counts, edges = np.histogram(h, bins=max(3, int((hi - lo) / 0.002)), range=(lo, hi))
    smooth = uniform_filter1d(counts.astype(float), 3)
    i = int(np.nonzero(smooth >= 0.3 * smooth.max())[0][0])
    while i + 1 < len(smooth) and smooth[i + 1] >= smooth[i]:
        i += 1
    seed = 0.5 * (edges[i] + edges[i + 1])
    sel = np.abs(h - seed) < 0.012
    p0, n = points[sel].mean(axis=0), up
    for _ in range(6):
        p0 = points[sel].mean(axis=0)
        _, _, vt = np.linalg.svd(points[sel] - p0, full_matrices=False)
        n = vt[2] if vt[2] @ up > 0 else -vt[2]
        r = (points - p0) @ n
        new = np.abs(r) < inlier_m
        if np.array_equal(new, sel) or new.sum() < 100:
            break
        sel = new
    return p0, n


def _circle_lsq(xy: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    c = sol[:2]
    return c, float(np.sqrt(max(sol[2] + c @ c, 1e-12)))


def _fit_circle(xy: np.ndarray, r_range: tuple[float, float], tol: float, rng: np.random.Generator,
                iters: int = 300) -> tuple[np.ndarray, float, float] | None:
    """RANSAC circle (radius gated), then least squares on the inliers. Returns centre, radius, inlier share."""
    if len(xy) < 12:
        return None
    best, best_in = None, -1
    for _ in range(iters):
        s = xy[rng.choice(len(xy), 3, replace=False)]
        try:
            c, r = _circle_lsq(s)
        except np.linalg.LinAlgError:
            continue
        if not (r_range[0] <= r <= r_range[1]):
            continue
        inl = int((np.abs(np.linalg.norm(xy - c, axis=1) - r) < tol).sum())
        if inl > best_in:
            best, best_in = (c, r), inl
    if best is None:
        return None
    c, r = best
    for _ in range(3):
        m = np.abs(np.linalg.norm(xy - c, axis=1) - r) < tol
        if m.sum() < 8:
            break
        c, r = _circle_lsq(xy[m])
    m = np.abs(np.linalg.norm(xy - c, axis=1) - r) < tol
    return c, r, float(m.mean())


def _obb(cx: float, cy: float, z_bottom: float, z_top: float, r: float) -> dict:
    """Upright cylinder as an OBB: centre on the axis, z-extent from ``z_bottom`` to ``z_top``."""
    return {"center": {"x": float(cx), "y": float(cy), "z": float(0.5 * (z_bottom + z_top))},
            "extent": {"x": float(r), "y": float(r), "z": float(0.5 * (z_top - z_bottom))},
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}


def run(
    ctx: NodeContext,
    cameras: Any,
    camera_name: str = "agentview",
    workspace_min: Any = (0.15, -0.5),
    workspace_max: Any = (0.85, 0.5),
    min_height_m: float = 0.006,
    max_height_m: float = 0.16,
    grid_m: float = 0.005,
    mug_radius_range: Any = (0.033, 0.052),
    plate_radius_range: Any = (0.055, 0.075),
    plate_rim_band_m: float = 0.005,
    mug_min_height_m: float = 0.04,
    min_yellow_frac: float = 0.04,
    max_white_red_frac: float = 0.05,
    require: Any = ("white_mug", "yellow_mug", "left_plate", "right_plate"),
) -> Output:
    frame = _frame(cameras, camera_name)
    if frame is None:
        raise RuntimeError(f"no camera frame named {camera_name!r}")
    world, valid, rgb = _world(frame)
    lo, hi = np.asarray(workspace_min, float), np.asarray(workspace_max, float)
    inside = valid & (world[..., 0] > lo[0]) & (world[..., 0] < hi[0]) & (world[..., 1] > lo[1]) \
        & (world[..., 1] < hi[1]) & (world[..., 2] < 0.4) & (world[..., 2] > -0.2)
    p0, n = _fit_plane(world[inside][::3])
    height = np.where(inside, (world - p0) @ n, np.nan)
    table_z = float(p0[2] - (p0[:2] @ n[:2]) / n[2]) if abs(n[2]) > 0.5 else float(p0[2])
    obj = inside & (height >= min_height_m) & (height <= max_height_m)
    pts, hts, cols = world[obj], height[obj], rgb[obj]
    shape = (int((hi[0] - lo[0]) / grid_m) + 1, int((hi[1] - lo[1]) / grid_m) + 1)

    def clusters(sel: np.ndarray) -> list[np.ndarray]:
        """Index sets of ``pts[sel]`` grouped by footprint on a top-down grid."""
        idx = np.nonzero(sel)[0]
        gx = np.floor((pts[idx, 0] - lo[0]) / grid_m).astype(int)
        gy = np.floor((pts[idx, 1] - lo[1]) / grid_m).astype(int)
        occ = np.zeros(shape, bool)
        occ[gx, gy] = True
        labels, n_lab = label(binary_dilation(occ, iterations=1), structure=np.ones((3, 3), bool))
        pl = labels[gx, gy]
        return [idx[pl == lab] for lab in range(1, n_lab + 1) if (pl == lab).sum() >= 150]

    def describe(ix: np.ndarray) -> dict:
        p, h, c = pts[ix], hts[ix], cols[ix]
        r_, g_, b_ = c[:, 0], c[:, 1], c[:, 2]
        return {"n": int(len(ix)), "top": float(np.percentile(h, 98)),
                "span": float(np.max(np.ptp(p[:, :2], axis=0))),
                "yellow": float(((r_ > 110) & (g_ > 90) & (b_ < 0.65 * g_)).mean()),
                "red": float(((r_ > 90) & (g_ < 0.55 * r_) & (b_ < 0.6 * r_)).mean()),
                "mean_xy": p[:, :2].mean(axis=0).round(4).tolist(),
                "z_top": float(np.percentile(p[:, 2], 98))}

    rng = np.random.default_rng(0)
    mugs, plates, others = [], [], []
    # pass 1 - mugs: what stands clearly above any plate rim, so a mug touching a plate stays apart
    for ix in clusters(hts >= mug_min_height_m):
        info = describe(ix)
        if not (0.07 <= info["top"] <= 0.17 and info["span"] < 0.2):
            others.append(info)
            continue
        rim = hts[ix] >= info["top"] - 0.012
        fit = _fit_circle(pts[ix][rim, :2], tuple(mug_radius_range), 0.004, rng)
        if fit is None:
            others.append({**info, "why": "no rim circle"})
            continue
        info.update(center=fit[0].round(4).tolist(), radius=round(fit[1], 4), inliers=round(fit[2], 3),
                    z_low=table_z)
        mugs.append(info)
    # pass 2 - plates: the low points, minus every mug's footprint
    low = hts < mug_min_height_m
    for d in mugs:
        low &= np.hypot(pts[:, 0] - d["center"][0], pts[:, 1] - d["center"][1]) > d["radius"] + 0.012
    for ix in clusters(low):
        info = describe(ix)
        if not (info["top"] < 0.035 and info["span"] > 0.05):
            others.append(info)
            continue
        p, h = pts[ix], hts[ix]
        # the raised outer rim: the top few millimetres of the dish
        ring = h >= info["top"] - plate_rim_band_m
        fit = _fit_circle(p[ring, :2], tuple(plate_radius_range), 0.005, rng)
        if fit is None:
            others.append({**info, "why": "no plate circle"})
            continue
        info.update(center=fit[0].round(4).tolist(), radius=round(fit[1], 4), inliers=round(fit[2], 3))
        near = np.linalg.norm(p[:, :2] - fit[0], axis=1) < 0.025
        # the dish floor the cup will stand on (falls back to the rim minus a nominal depth)
        info["z_floor"] = float(np.median(p[near, 2])) if near.sum() > 20 else info["z_top"] - 0.012
        plates.append(info)

    summary = {"table_z": table_z, "mugs": mugs, "plates": plates, "others": others[:8]}
    log.info("tabletop", extra={"data": summary})
    found: dict[str, dict] = {}
    yellow = [d for d in mugs if d["yellow"] >= min_yellow_frac]
    if yellow:
        found["yellow_mug"] = max(yellow, key=lambda d: d["yellow"])
    white = [d for d in mugs if d["yellow"] < min_yellow_frac and d["red"] < max_white_red_frac]
    if white:
        found["white_mug"] = min(white, key=lambda d: d["red"] + d["yellow"])
    left = [d for d in plates if d["center"][1] < 0.0]
    right = [d for d in plates if d["center"][1] > 0.0]
    if left:
        found["left_plate"] = min(left, key=lambda d: d["center"][1])
    if right:
        found["right_plate"] = max(right, key=lambda d: d["center"][1])
    missing = [k for k in require if k not in found]
    if missing:
        raise RuntimeError(f"tabletop: did not find {missing}: {len(mugs)} mug(s), {len(plates)} plate(s): {summary}")

    def obb(key):
        d = found.get(key)
        if not d:
            return {}
        bottom = d["z_floor"] if "plate" in key else d["z_low"]
        return _obb(d["center"][0], d["center"][1], bottom, d["z_top"], d["radius"])

    return {"route": "found", "white_mug_obb": obb("white_mug"), "yellow_mug_obb": obb("yellow_mug"),
            "left_plate_obb": obb("left_plate"), "right_plate_obb": obb("right_plate"),
            "table_z": table_z, "summary": summary}
