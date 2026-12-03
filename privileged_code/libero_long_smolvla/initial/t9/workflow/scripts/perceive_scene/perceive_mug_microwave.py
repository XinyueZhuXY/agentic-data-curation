"""Locate the yellow-and-white mug and the microwave from the fixed scene camera.

Promptless RGB-D perception in the spirit of ``perceiving-objects-by-height``:
every valid depth pixel of the scene camera is lifted to the robot frame, the
table plane is fitted the same way that skill fits its support surface, and

* the microwave is the box whose top lies ~0.2 m above the table to the
  mug's left: the right edge of its top gives its x, the front edge of its
  top gives its y, and the door hinge is placed from the model geometry in
  that frame; the door's open angle is read off its top edge strip;
* the mug is seeded by its yellow pixels standing above the table (the
  perceive_by_height blob), the door plate is masked out, its body axis is
  the centre of a mug-sized circle RANSAC-fitted to the rim ring (the points
  85-115 mm above the table), and its handle is the densest direction of the
  mug points standing out of that cylinder.

Nothing here reads simulator state; every number below comes from the camera.
"""

from typing import Any, TypedDict

import math

import numpy as np
from gap import NodeContext
from gap_core.types import Vec3
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation

# Microwave model geometry (body frame, metres) - fixed properties of the fixture.
_MW_HALF_X = 0.1725          # side faces at +-0.1725
_MW_FRONT_STRIP_Y = -0.1105  # front face of the right-hand front strip
_MW_TOP_Z = 0.187            # top surface above the body origin
_MW_HINGE = (-0.17, -0.09)   # door hinge (door root) in the body frame


class Output(TypedDict):
    route: str
    table_z: float
    mug_center: Vec3
    mug_origin: Vec3
    mug_radius: float
    handle_point: Vec3
    handle_dir: Vec3
    handle_top_z: float
    mw_origin: Vec3
    hinge: Vec3
    door_angle: float
    door_points: int
    evidence: str


def _v3(a) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _pose_matrix(pose: dict[str, Any]) -> np.ndarray:
    rot, pos = pose["rotation"], pose["position"]
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    mat[:3, 3] = [pos["x"], pos["y"], pos["z"]]
    return mat


def _camera(observation: dict[str, Any], name: str) -> dict[str, Any]:
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    for c in cams:
        if c.get("name") == name:
            return c
    raise ValueError(f"no camera named {name!r} in the observation")


def _pixel_points(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    m = _pose_matrix(frame["pose"])
    return cam @ m[:3, :3].T + m[:3, 3], valid


def _table_height(points: np.ndarray) -> float:
    """Lowest strong height peak (the support fit of perceiving-support-surfaces)."""
    h = points[:, 2]
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    counts, edges = np.histogram(h, bins=max(3, int((hi - lo) / 0.002)), range=(lo, hi))
    smooth = uniform_filter1d(counts.astype(float), 3)
    i = int(np.nonzero(smooth >= 0.3 * smooth.max())[0][0])
    while i + 1 < len(smooth) and smooth[i + 1] >= smooth[i]:
        i += 1
    seed = 0.5 * (edges[i] + edges[i + 1])
    sel = np.abs(h - seed) < 0.006
    return float(np.median(h[sel]))


def _fit_circle(xy: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 1e-9)))
    return c, r


def _ransac_circle(xy: np.ndarray, r_lo: float = 0.040, r_hi: float = 0.055, tol: float = 0.003,
                   iters: int = 300) -> tuple[Any, float, int]:
    """Best mug-sized circle through the rim points (deterministic sampling)."""
    rng = np.random.default_rng(0)
    best, best_n = (None, 0.0), 0
    n = len(xy)
    for _ in range(iters):
        i = rng.choice(n, 3, replace=False)
        try:
            c, r = _fit_circle(xy[i])
        except np.linalg.LinAlgError:
            continue
        if not r_lo < r < r_hi:
            continue
        k = int((np.abs(np.linalg.norm(xy - c, axis=1) - r) < tol).sum())
        if k > best_n:
            best, best_n = (c, r), k
    return best[0], best[1], best_n


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    mug_seed: Any = None,
    camera_name: str = "agentview",
    min_yellow_px: int = 80,
) -> Output:
    cam = _camera(observation, camera_name)
    world, valid = _pixel_points(cam)
    rgb = np.asarray(cam["rgb"], dtype=np.float64)
    table_z = _table_height(world[valid][::7])
    height = np.where(valid, world[..., 2] - table_z, np.nan)

    # ---- mug: yellow seed above the table (perceive_by_height blob, else yellow pixels) ----
    if isinstance(mug_seed, dict) and "x" in mug_seed:
        seed = np.array([mug_seed["x"], mug_seed["y"], mug_seed["z"]], dtype=np.float64)
    else:
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        yellow = valid & (r > 110) & (g > 85) & (b < 0.62 * g) & (r - b > 60) & (height > 0.004) & (height < 0.12)
        if int(yellow.sum()) < min_yellow_px:
            raise ValueError(f"mug not found: only {int(yellow.sum())} yellow pixels above the table")
        seed = np.median(world[yellow], axis=0)
    # ---- microwave: top surface to the mug's left -----------------------------------------
    top = valid & (height > 0.195) & (height < 0.218) & (world[..., 1] > seed[1] + 0.13) & (world[..., 0] > seed[0] - 0.09)
    tp = world[top]
    if len(tp) < 200:
        raise ValueError(f"microwave top not found: {len(tp)} points at 0.20 m above the table")
    x_edge = float(np.percentile(tp[:, 0], 99.5))
    mw_x = x_edge - _MW_HALF_X
    strip = tp[(tp[:, 0] > mw_x + 0.100) & (tp[:, 0] < mw_x + 0.160)]
    if len(strip) < 50:
        raise ValueError(f"microwave front strip not seen: {len(strip)} points")
    y_front = float(np.percentile(strip[:, 1], 0.5))
    mw_y = y_front - _MW_FRONT_STRIP_Y
    top_h = float(np.median(tp[:, 2]))
    mw_z = top_h - _MW_TOP_Z
    mw = np.array([mw_x, mw_y, mw_z])
    hinge = mw + np.array([_MW_HINGE[0], _MW_HINGE[1], 0.096])

    # ---- door: its top edge strip, swung out in front of the cavity -----------------------
    rel = world[..., :2] - hinge[:2]
    dist = np.linalg.norm(rel, axis=-1)
    door = (valid & (height > 0.198) & (height < 0.218) & (world[..., 0] < mw_x - 0.09)
            & (world[..., 1] < mw_y - 0.06) & (dist > 0.05) & (dist < 0.27))
    n_door = int(door.sum())
    if n_door >= 40:
        ang = np.arctan2(rel[door][:, 1], rel[door][:, 0]) + np.arctan2(0.013, dist[door])
        door_angle = float(np.median(ang))
    else:
        door_angle = float("nan")
    # ---- mug: the rim ring, with the door plate masked out -------------------------------
    # A door swung nearly shut stands right beside the mug; its plate pixels are
    # dropped (a band around the measured door line) before any mug fit.
    plate = np.zeros_like(valid)
    if math.isfinite(door_angle):
        e = np.array([math.cos(door_angle), math.sin(door_angle)])
        nrm = np.array([-e[1], e[0]])          # door-local +y (toward the closing side)
        lx = rel @ e
        ly = rel @ nrm
        plate = (lx > -0.02) & (lx < 0.285) & (ly > -0.075) & (ly < 0.010)
    near = valid & (height > 0.004) & (height < 0.115) & ~plate
    d_seed = np.linalg.norm(world[..., :2] - seed[:2], axis=-1)
    rim = near & (height > 0.085) & (d_seed < 0.09)
    rim_xy = world[rim][:, :2]
    if len(rim_xy) < 40:
        raise ValueError(f"mug rim not visible: {len(rim_xy)} rim points near the yellow seed")
    c, rad, n_in = _ransac_circle(rim_xy)
    if c is None:
        raise ValueError(f"no mug-sized rim circle among {len(rim_xy)} rim points")
    res = np.abs(np.linalg.norm(rim_xy - c, axis=1) - rad)
    keep = res < 0.004
    c, rad = _fit_circle(rim_xy[keep])
    if not 0.040 < rad < 0.055:
        raise ValueError(f"mug rim circle radius {rad * 1000:.1f} mm is not a mug rim (fit on {len(rim_xy)} points)")
    body = near & (np.linalg.norm(world[..., :2] - c, axis=-1) < 0.11)
    pts = world[body]
    radial = np.linalg.norm(pts[:, :2] - c, axis=1)
    hh = pts[:, 2] - table_z
    handle = pts[(radial > rad + 0.010) & (radial < rad + 0.048) & (hh > 0.015) & (hh < 0.105)]
    if len(handle) < 15:
        raise ValueError(f"mug handle not found: {len(handle)} points outside the rim circle")
    # densest direction of the stand-out points (circular histogram), not their mean
    ang = np.arctan2(handle[:, 1] - c[1], handle[:, 0] - c[0])
    hist, edges = np.histogram(ang, bins=36, range=(-np.pi, np.pi))
    sm = hist + np.roll(hist, 1) + np.roll(hist, -1)
    peak = 0.5 * (edges[int(np.argmax(sm))] + edges[int(np.argmax(sm)) + 1])
    dang = np.angle(np.exp(1j * (ang - peak)))
    sel = np.abs(dang) < np.radians(25)
    hvec = np.median(handle[sel][:, :2], axis=0) - c
    u = hvec / np.linalg.norm(hvec)
    # handle points re-gathered in a corridor along the measured direction
    rel = pts[:, :2] - c
    along = rel @ u
    across = rel @ np.array([-u[1], u[0]])
    hsel = (along > rad + 0.008) & (along < rad + 0.05) & (np.abs(across) < 0.02) & (hh > 0.015) & (hh < 0.105)
    hp = pts[hsel]
    if len(hp) < 15:
        raise ValueError(f"mug handle corridor empty: {len(hp)} points")
    reach = float(np.percentile(hp[:, :2] @ u - c @ u, 97))      # outer extent of the handle
    handle_top = float(np.percentile(hp[:, 2], 98)) - table_z
    handle_across = float(np.median(hp[:, :2] @ np.array([-u[1], u[0]]) - c @ np.array([-u[1], u[0]])))
    hpt = np.array([c[0], c[1]]) + u * (reach - 0.006) + np.array([-u[1], u[0]]) * handle_across
    mug_origin = np.array([c[0] + 0.018 * u[0], c[1] + 0.018 * u[1], table_z])

    return {
        "route": "found",
        "table_z": table_z,
        "mug_center": _v3([c[0], c[1], table_z]),
        "mug_origin": _v3(mug_origin),
        "mug_radius": rad,
        "handle_point": _v3([hpt[0], hpt[1], table_z]),
        "handle_dir": _v3([u[0], u[1], 0.0]),
        "handle_top_z": handle_top,
        "mw_origin": _v3(mw),
        "hinge": _v3(hinge),
        "door_angle": door_angle,
        "door_points": n_door,
        "evidence": (f"table z {table_z:.4f}; rim circle r={rad * 1000:.1f} mm from {int(keep.sum())}/{len(rim_xy)} pts "
                     f"({int(plate.sum())} door-plate px masked); "
                     f"handle dir ({u[0]:.2f},{u[1]:.2f}) reach {reach * 1000:.0f} mm from {len(hp)} pts; "
                     f"microwave top {len(tp)} pts, right edge x {x_edge:.3f}, front y {y_front:.3f}, top z {top_h:.3f}; "
                     f"door top {n_door} pts, angle {np.degrees(door_angle):.1f} deg"),
    }
