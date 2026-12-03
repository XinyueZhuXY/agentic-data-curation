"""Shared geometry helpers for the pot-on-cooktop graph (camera geometry, poses)."""
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation as R

TABLE_Z = 0.7517


def cams(obs: dict) -> dict:
    c = obs["cameras"]
    return c if isinstance(c, dict) else {x["name"]: x for x in c}


def world_points(cam: dict):
    K = np.asarray(cam["intrinsics"], float)
    M = np.asarray(cam["pose_mat"], float)
    dep = np.asarray(cam["depth"], float)
    h, w = dep.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(dep) & (dep > 0.05) & (dep < 5.0)
    z = np.where(valid, dep, 0.0)
    p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1)
    return p @ M[:3, :3].T + M[:3, 3], valid


def fit_circle(xy: np.ndarray):
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    sol = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)[0]
    c = sol[:2]
    return c, float(np.sqrt(max(sol[2] + c @ c, 1e-9)))


def frame(z_axis, x_hint) -> np.ndarray:
    z = np.asarray(z_axis, float); z = z / np.linalg.norm(z)
    x = np.asarray(x_hint, float); x = x - z * (x @ z); x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def pinch_frame(psi_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """Fingers point horizontally at yaw psi (tilted down by pitch), jaws close vertically."""
    ps, pt = np.radians(psi_deg), np.radians(pitch_deg)
    d = [np.cos(ps) * np.cos(pt), np.sin(ps) * np.cos(pt), -np.sin(pt)]
    return frame(d, [0, 0, 1])


def pose(p, Rm) -> dict:
    q = R.from_matrix(np.asarray(Rm, float)).as_quat()
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])}}


def pose_pos(pz: Any) -> np.ndarray:
    if isinstance(pz, dict) and "pose" in pz:
        pz = pz["pose"]
    p = pz["position"]
    return np.array([p["x"], p["y"], p["z"]], float)


def ik_ok(ctx, pz: dict, arm_id: int) -> bool:
    try:
        r = ctx.tool("robot.solve_ik", pose=pz, arm_id=arm_id)
    except Exception:
        return False
    if isinstance(r, dict):
        for k in ("ok", "success", "reachable", "solved"):
            if k in r:
                return bool(r[k])
    return r is not None


def handle_model(c, R, axis, rim_z, leg_half=0.043, bend_radial=0.008, tilt_deg=30.0, step=0.003):
    """3-D sample points of both wire handles for a pot centred at c (xy) with wall radius R and handle axis
    `axis` (rad): straight legs out of the wall to the bend, a half circle beyond, rising outward at tilt."""
    rc = R + bend_radial
    tan = np.tan(np.radians(tilt_deg))
    pts = []
    for s in (1.0, -1.0):
        a = axis + (0 if s > 0 else np.pi)
        u = np.array([np.cos(a), np.sin(a)]); t = np.array([-np.sin(a), np.cos(a)])
        loc = []
        for r in np.arange(R - 0.002, rc, step):
            loc += [(r, leg_half), (r, -leg_half)]
        for th in np.linspace(0, np.pi, 40):
            loc.append((rc + leg_half * np.sin(th), leg_half * np.cos(th)))
        for r, q in loc:
            xy = np.asarray(c[:2]) + r * u + q * t
            pts.append([xy[0], xy[1], rim_z - 0.0015 + (r - (R + 0.023)) * tan])
    return np.asarray(pts)


def fit_handle_axis(points, c, R, rim_z, axis0, span_deg=25.0, step_deg=0.5):
    """Handle axis (rad) whose U-shaped wire model lies closest to the observed handle points."""
    from scipy.spatial import cKDTree
    best = (np.inf, axis0)
    pts = np.asarray(points, float)
    for da in np.arange(-span_deg, span_deg + 1e-9, step_deg):
        ax = axis0 + np.radians(da)
        tree = cKDTree(handle_model(c, R, ax, rim_z))
        dist, _ = tree.query(pts)
        score = float(np.mean(np.minimum(dist, 0.03)))
        if score < best[0]:
            best = (score, ax)
    return best[1], best[0]
