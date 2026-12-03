"""Shared helpers for the tape-handover graph: poses, per-episode kinematics, seeded IK, joint
trajectories, wrist-camera point clouds and ring (annulus) fitting.

Everything here is computed from the robot's own model (robot.forward_kinematics) and camera data;
no simulator state is read.
"""
from __future__ import annotations

from typing import Any

import os

import numpy as np
from scipy.spatial.transform import Rotation

LO = np.array([-2.61799, 0.0, 0.0, -1.5708, -1.5708, -2.0944])
HI = np.array([3.05433, 3.65, 3.66519, 1.5708, 1.5708, 2.0944])


# ----------------------------------------------------------------------------- poses
def vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def mat(pose: Any) -> np.ndarray:
    if isinstance(pose, dict) and "pose" in pose and "position" not in pose:
        pose = pose["pose"]
    if isinstance(pose, dict):
        q = pose["rotation"]
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
        m[:3, 3] = vec(pose["position"])
        return m
    a = np.asarray(pose, dtype=np.float64)
    if a.shape == (7,):
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat([a[4], a[5], a[6], a[3]]).as_matrix()
        m[:3, 3] = a[:3]
        return m
    return a.reshape(4, 4)


def pose(m: np.ndarray) -> dict:
    x, y, z, w = Rotation.from_matrix(m[:3, :3]).as_quat()
    p = m[:3, 3]
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def frame_from(approach: Any, close: Any, origin: Any) -> np.ndarray:
    """TCP frame with z = approach, y = close axis (orthogonalised), at origin."""
    z = vec(approach)
    z = z / np.linalg.norm(z)
    y = vec(close)
    y = y - (y @ z) * z
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    m = np.eye(4)
    m[:3, :3] = np.column_stack([x, y, z])
    m[:3, 3] = vec(origin)
    return m


def pose_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(np.degrees(np.arccos(np.clip(c, -1, 1))))


# ----------------------------------------------------------------------------- kinematics
def _skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def _exp6(s, th):
    w, v = s[:3], s[3:]
    W = _skew(w)
    R = np.eye(3) + np.sin(th) * W + (1 - np.cos(th)) * W @ W
    p = (np.eye(3) * th + (1 - np.cos(th)) * W + (th - np.sin(th)) * W @ W) @ v
    X = np.eye(4)
    X[:3, :3] = R
    X[:3, 3] = p
    return X


def _log_rot(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    return a / (2 * np.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def identify(ctx: Any, arm_id: int) -> dict:
    """Product-of-exponentials model of one arm from 7 forward-kinematics queries (no sim steps)."""
    d = 0.3
    Q = [np.zeros(6)] + [np.eye(6)[i] * d for i in range(6)]
    r = ctx.tool("robot.forward_kinematics", arm_id=arm_id, joint_configs=[q.tolist() for q in Q])
    P = [mat(p) for p in r["poses"]]
    M = P[0]
    S = []
    Minv = np.linalg.inv(M)
    for i in range(6):
        X = P[1 + i] @ Minv
        w = _log_rot(X[:3, :3])
        th = np.linalg.norm(w)
        w = w / th
        # v from p = (I th + (1-cos) W + (th - sin) W^2) v
        W = _skew(w)
        G = np.eye(3) * th + (1 - np.cos(th)) * W + (th - np.sin(th)) * W @ W
        v = np.linalg.solve(G, X[:3, 3])
        S.append(np.r_[w, v])
    return {"M": M.tolist(), "S": np.array(S).tolist(), "q": list(r.get("joint_config") or [])}


def fk(kin: dict, q: Any) -> np.ndarray:
    M = np.asarray(kin["M"])
    S = np.asarray(kin["S"])
    X = np.eye(4)
    for i in range(6):
        X = X @ _exp6(S[i], q[i])
    return X @ M


def _jac(kin, q):
    S = np.asarray(kin["S"])
    J = np.zeros((6, 6))
    X = np.eye(4)
    for i in range(6):
        R, p = X[:3, :3], X[:3, 3]
        w = R @ S[i][:3]
        v = R @ S[i][3:] + np.cross(p, w)
        J[:, i] = np.r_[w, v]
        X = X @ _exp6(S[i], q[i])
    return J


def ik(kin: dict, T: np.ndarray, q0: Any, iters: int = 80, rot_w: float = 0.3, tol_m: float = 2e-4,
       tol_rad: float = 2e-3, free_roll: bool = False) -> tuple[np.ndarray, bool]:
    """Damped least squares IK within joint limits; gives up early when it stalls far from the goal."""
    M = np.asarray(kin["M"])
    S = np.asarray(kin["S"])
    q = np.clip(np.array(q0, dtype=float), LO, HI)
    best = 1e9
    stall = 0
    for it in range(iters):
        X = np.eye(4)
        J = np.zeros((6, 6))
        for i in range(6):
            R, p = X[:3, :3], X[:3, 3]
            w = R @ S[i][:3]
            J[:, i] = np.r_[w, R @ S[i][3:] + np.cross(p, w)]
            X = X @ _exp6(S[i], q[i])
        X = X @ M
        dp = T[:3, 3] - X[:3, 3]
        dw = _log_rot(T[:3, :3] @ X[:3, :3].T)
        if np.linalg.norm(dp) < tol_m and np.linalg.norm(dw) < tol_rad:
            return q, True
        e = np.linalg.norm(dp) + 0.05 * np.linalg.norm(dw)
        if e < best * 0.97:
            best = e
            stall = 0
        else:
            stall += 1
            if stall > 8 and e > 0.003:
                break
        p = X[:3, 3]
        Jv = J[3:] - _skew(p) @ J[:3]
        A = np.vstack([Jv, J[:3] * rot_w])
        ev = np.r_[dp, dw * rot_w]
        dq = A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(6), ev)
        n = np.abs(dq).max()
        if n > 0.25:
            dq *= 0.25 / n
        q = np.clip(q + dq, LO, HI)
    X = fk(kin, q)
    dp = np.linalg.norm(T[:3, 3] - X[:3, 3])
    dw = np.linalg.norm(_log_rot(T[:3, :3] @ X[:3, :3].T))
    return q, bool(dp < 1e-3 and dw < 1e-2)


SEEDS = [
    [0.0, 1.2, 1.0, 0.0, 0.0, 0.0],
    [0.0, 1.8, 1.2, -0.6, 0.0, 0.0],
    [-0.4, 1.7, 1.1, -0.7, 0.0, 1.0],
    [0.4, 1.7, 1.1, -0.7, 0.0, -1.0],
    [0.0, 1.5, 1.5, -1.0, 0.0, 0.0],
    [-0.5, 2.2, 1.8, -1.0, 0.0, 1.0],
    [0.5, 2.2, 1.8, -1.0, 0.0, -1.0],
    [0.0, 2.4, 2.2, -1.3, 0.0, 0.0],
    [0.0, 0.8, 0.6, 0.6, 0.0, 0.0],
]


def margin(q: np.ndarray) -> float:
    """Smallest distance to a joint limit (rad)."""
    return float(np.min(np.minimum(q - LO, HI - q)))


def solve(kin: dict, T: np.ndarray, q_now: Any, extra_seeds: list | None = None, free_roll: bool = False,
          min_margin: float = 0.02) -> np.ndarray | None:
    """IK from the current configuration first, then a fixed seed set; the solution nearest q_now wins."""
    q_now = np.asarray(q_now, dtype=float)
    best = None
    seeds = [q_now] + [np.asarray(s, float) for s in (extra_seeds or [])] + [np.asarray(s, float) for s in SEEDS]
    for s in seeds:
        q, ok = ik(kin, T, s, free_roll=free_roll)
        if not ok or margin(q) < min_margin:
            continue
        cost = float(np.max(np.abs(q - q_now)))
        if best is None or cost < best[0] - 1e-6:
            best = (cost, q)
            if cost < 0.05:
                break
    return None if best is None else best[1]


def line_path(kin: dict, q_start: Any, T_end: np.ndarray, step_m: float = 0.004, step_deg: float = 2.0,
              free_roll: bool = False) -> list | None:
    """Joint waypoints that move the TCP along a straight line (slerped rotation) from FK(q_start) to T_end."""
    q = np.asarray(q_start, dtype=float)
    A = fk(kin, q)
    dp, da = pose_err(A, T_end)
    n = max(1, int(np.ceil(max(dp / step_m, da / step_deg))))
    r0 = Rotation.from_matrix(A[:3, :3])
    r1 = Rotation.from_matrix(T_end[:3, :3])
    rel = (r1 * r0.inv()).as_rotvec()
    out = []
    for k in range(1, n + 1):
        t = k / n
        T = np.eye(4)
        T[:3, :3] = (Rotation.from_rotvec(rel * t) * r0).as_matrix()
        T[:3, 3] = A[:3, 3] + t * (T_end[:3, 3] - A[:3, 3])
        qn, ok = ik(kin, T, q, iters=60, free_roll=free_roll)
        if not ok or np.max(np.abs(qn - q)) > 0.3:
            return None
        out.append(qn)
        q = qn
    return out


def densify(qs: list, max_step: float) -> list:
    """Insert joint waypoints so no joint moves more than max_step between consecutive waypoints."""
    out = [np.asarray(qs[0], float)]
    for b in qs[1:]:
        a = out[-1]
        b = np.asarray(b, float)
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / max_step)))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return out


def smooth_joint_move(q0: Any, q1: Any, max_vel: float = 1.2, dt: float = 0.05, min_steps: int = 3) -> list:
    """Cosine-eased joint interpolation whose peak joint speed is about max_vel rad/s."""
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float)
    d = np.max(np.abs(q1 - q0))
    n = max(min_steps, int(np.ceil(d * (np.pi / 2) / (max_vel * dt))))
    return [q0 + (q1 - q0) * (1 - np.cos(np.pi * k / n)) / 2 for k in range(1, n + 1)]


def joints(ctx: Any, arm_id: int) -> np.ndarray:
    return np.asarray(ctx.tool("robot.forward_kinematics", arm_id=arm_id)["joint_config"], dtype=float)


_OFF: dict = {}     # per-arm joint command offset that cancels the steady-state (gravity) tracking error


def offset(arm_id: int) -> np.ndarray:
    return _OFF.setdefault(int(arm_id), np.zeros(6))


def run_dual(ctx: Any, q0s: list | None, q1s: list | None, settle_steps: int = 0) -> dict:
    """Stream both arms together (commands = desired joints + the arm's sag offset); the shorter track
    holds its last waypoint; an arm without a track holds its current command."""
    tracks = {}
    if q0s:
        tracks["0"] = [[float(v) for v in (np.asarray(q) + offset(0))] for q in q0s]
    if q1s:
        tracks["1"] = [[float(v) for v in (np.asarray(q) + offset(1))] for q in q1s]
    if not tracks:
        return {}
    n = max(len(v) for v in tracks.values())
    for k in tracks:
        tracks[k] = tracks[k] + [tracks[k][-1]] * (n - len(tracks[k]))
    return ctx.tool("robot.stream_dual", tracks=tracks, settle_steps=int(settle_steps))


def run_path(ctx: Any, arm_id: int, qs: list) -> dict:
    return run_dual(ctx, qs if arm_id == 0 else None, qs if arm_id == 1 else None)


def wait_still(ctx: Any, arm_ids=(0, 1), tol_rad: float = 0.0015, chunk: int = 2, max_steps: int = 24) -> int:
    prev = [joints(ctx, a) for a in arm_ids]
    waited = 0
    while waited < max_steps:
        ctx.tool("robot.wait_steps", steps=int(chunk))
        waited += chunk
        cur = [joints(ctx, a) for a in arm_ids]
        if all(np.max(np.abs(c - p)) < tol_rad for c, p in zip(cur, prev)):
            return waited
        prev = cur
    return waited


def correct(ctx: Any, targets: dict, tol: float = 0.003, rounds: int = 2, steps: int = 4,
            max_err: float = 0.06, max_off: float = 0.07) -> float:
    """Proprioceptive re-aim: re-command each arm with the measured joint error added to its offset.
    An error larger than max_err on any joint means contact, not sag: that arm is left alone."""
    worst = 0.0
    for _ in range(rounds):
        tracks = {}
        worst = 0.0
        for a, q in targets.items():
            err = np.asarray(q) - joints(ctx, a)
            worst = max(worst, float(np.max(np.abs(err))))
            if np.max(np.abs(err)) > max_err:
                continue
            if np.max(np.abs(err)) > tol:
                old = offset(a).copy()
                _OFF[int(a)] = np.clip(old + err, -max_off, max_off)
                tracks[int(a)] = [np.asarray(q) + (old - offset(a)) * (1 - (k + 1) / steps) for k in range(steps)]
        if not tracks:
            break
        run_dual(ctx, tracks.get(0), tracks.get(1))
        ctx.tool("robot.wait_steps", steps=3)
    return worst


# ----------------------------------------------------------------------------- cameras
def camera(obs: dict, name: str) -> dict:
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = [dict(v, name=k) for k, v in cams.items()]
    for c in cams:
        if c.get("name") == name:
            return c
    raise ValueError(f"no camera {name}")


def cam_matrix(c: dict) -> np.ndarray:
    if c.get("pose_mat") is not None:
        return np.asarray(c["pose_mat"], dtype=float)
    return mat(c["pose"])


def cloud(c: dict, stride: int = 1, max_depth: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    D = np.asarray(c["depth"], dtype=float)[::stride, ::stride]
    K = np.asarray(c["intrinsics"], dtype=float)
    v, u = np.nonzero((D > 0) & (D < max_depth) & np.isfinite(D))
    z = D[v, u]
    u = u * stride
    v = v * stride
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    M = cam_matrix(c)
    return P @ M[:3, :3].T + M[:3, 3], u, v


def fit_circle(xy: np.ndarray) -> tuple[np.ndarray, float]:
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    c = s[:2]
    return c, float(np.sqrt(max(s[2] + c @ c, 1e-9)))


def fit_ring(xy: np.ndarray, iters: int = 30, rng_seed: int = 0) -> dict:
    """Centre, outer and inner radius of an annulus seen from above (points on its top face/walls).

    RANSAC-free robust fit: the centre minimises the spread of radial distances' extremes; start from
    an algebraic circle fit, then refine with the outer-edge points (radial distance percentile)."""
    c, r = fit_circle(xy)
    for _ in range(iters):
        d = np.linalg.norm(xy - c, axis=1)
        ro = np.percentile(d, 97)
        edge = xy[d > ro - 0.004]
        if len(edge) < 10:
            break
        c2, r2 = fit_circle(edge)
        if np.linalg.norm(c2 - c) < 1e-5:
            c = c2
            break
        c = c2
    d = np.linalg.norm(xy - c, axis=1)
    return {"center": c, "r_out": float(np.percentile(d, 98)), "r_in": float(np.percentile(d, 2))}


# ----------------------------------------------------------------------------- perception
def plane_fit(P: np.ndarray, iters: int = 5, keep: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Trimmed SVD plane fit: (point, unit normal with +z)."""
    S = P
    for _ in range(iters):
        c = S.mean(0)
        _, _, vt = np.linalg.svd(S - c, full_matrices=False)
        n = vt[2]
        if n[2] < 0:
            n = -n
        d = np.abs((P - c) @ n)
        thr = np.quantile(d, keep) if len(d) > 20 else d.max()
        S = P[d <= max(thr, 1e-4)]
    return S.mean(0), n


def level_correction(W: np.ndarray, roi_center: Any, r_min: float, r_max: float, z_true: float = 0.0,
                     band: float = 0.02, min_pts: int = 300) -> tuple[np.ndarray, dict]:
    """Rigid correction (two tilts + height) that puts the mat seen around roi_center onto z = z_true.

    The mat is the known support (robot.describe_workspace surface_z); a wrist camera's mount error
    shows up as a tilted / shifted mat, so the same correction applied to the object points removes
    most of it. Returns (4x4 correction, info)."""
    c = vec(list(roi_center)[:2] + [z_true]) if len(roi_center) == 2 else vec(roi_center)
    d = np.linalg.norm(W[:, :2] - c[:2], axis=1)
    m = (d > r_min) & (d < r_max) & (np.abs(W[:, 2] - z_true) < band)
    info = {"mat_points": int(m.sum())}
    T = np.eye(4)
    if m.sum() < min_pts:
        return T, info
    p0, n = plane_fit(W[m])
    tilt = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
    info.update({"tilt_deg": tilt, "height_mm": float((p0[2] - z_true) * 1000)})
    if tilt > 4.0:
        return T, info
    axis = np.cross(n, [0, 0, 1.0])
    s = np.linalg.norm(axis)
    R = np.eye(3) if s < 1e-9 else Rotation.from_rotvec(axis / s * np.arcsin(min(s, 1.0))).as_matrix()
    T[:3, :3] = R
    T[:3, 3] = p0 - R @ p0 + np.array([0.0, 0.0, z_true - p0[2]])
    return T, info


def apply(T: np.ndarray, W: np.ndarray) -> np.ndarray:
    return W @ T[:3, :3].T + T[:3, 3]


def largest_blob(P: np.ndarray, cell: float = 0.004) -> np.ndarray:
    """Mask of the largest 8-connected cluster of points on an xy grid."""
    from scipy import ndimage
    if len(P) == 0:
        return np.zeros(0, bool)
    ij = np.floor(P[:, :2] / cell).astype(int)
    ij -= ij.min(0)
    shape = ij.max(0) + 1
    if shape[0] * shape[1] > 4_000_000:
        return np.ones(len(P), bool)
    g = np.zeros(shape, bool)
    g[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(g, structure=np.ones((3, 3)))
    if n == 0:
        return np.ones(len(P), bool)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    return lab[ij[:, 0], ij[:, 1]] == k


def ring_from_points(xy: np.ndarray, center0: Any, nbins: int = 36, iters: int = 6) -> dict:
    """Annulus seen from one side: centre from the outer boundary (per angular bin, the farthest points),
    inner radius from the inner boundary."""
    c = np.asarray(center0, float)[:2]
    for _ in range(iters):
        d = xy - c
        ang = np.arctan2(d[:, 1], d[:, 0])
        rad = np.linalg.norm(d, axis=1)
        b = ((ang + np.pi) / (2 * np.pi) * nbins).astype(int) % nbins
        outer = []
        for k in range(nbins):
            sel = b == k
            if sel.sum() < 3:
                continue
            i = np.where(sel)[0]
            j = i[np.argsort(rad[i])[-max(1, len(i) // 10):]]
            outer.append(xy[j].mean(0))
        if len(outer) < 8:
            break
        c2, _ = fit_circle(np.array(outer))
        if np.linalg.norm(c2 - c) < 2e-5:
            c = c2
            break
        c = c2
    d = xy - c
    ang = np.arctan2(d[:, 1], d[:, 0])
    rad = np.linalg.norm(d, axis=1)
    b = ((ang + np.pi) / (2 * np.pi) * nbins).astype(int) % nbins
    ro, ri, cover = [], [], 0
    for k in range(nbins):
        sel = b == k
        if sel.sum() < 3:
            continue
        cover += 1
        ro.append(np.percentile(rad[sel], 95))
        ri.append(np.percentile(rad[sel], 5))
    return {"center": c.tolist(), "r_out": float(np.median(ro)) if ro else 0.0,
            "r_in": float(np.median(ri)) if ri else 0.0, "coverage": cover / nbins}


def _peak(z: np.ndarray, lo: float, hi: float, binw: float = 0.002, min_count: int = 50) -> float | None:
    z = z[(z > lo) & (z < hi)]
    if len(z) < min_count:
        return None
    h, e = np.histogram(z, bins=np.arange(lo, hi + binw, binw))
    k = int(np.argmax(h))
    zc = 0.5 * (e[k] + e[k + 1])
    sel = np.abs(z - zc) < 0.004
    return float(np.median(z[sel]))


def perceive_drawer(W: np.ndarray, roi: tuple = (0.22, 0.80, -0.80, -0.26)) -> dict:
    """Top drawer and housing from one depth view (world points, mat-corrected).

    Returns the drawer axis (yaw), centre line, front-panel outer face, housing front edge, floor and wall-top
    heights, all in the world frame. Box frame: u along the drawer's travel (+u = into the housing),
    v across."""
    x0, x1, y0, y1 = roi
    m = (W[:, 0] > x0) & (W[:, 0] < x1) & (W[:, 1] > y0) & (W[:, 1] < y1) & (W[:, 2] > 0.03) & (W[:, 2] < 0.26)
    P = W[m]
    z_top = _peak(P[:, 2], 0.125, 0.235, min_count=200)
    if z_top is None:
        raise RuntimeError("drawer: no housing top found")
    z_floor = _peak(P[:, 2], 0.045, z_top - 0.035, min_count=200)
    if z_floor is None:
        raise RuntimeError("drawer: no drawer floor found")
    floor = P[np.abs(P[:, 2] - z_floor) < 0.006]
    fk_ = largest_blob(floor, 0.006)
    floor = floor[fk_]
    fmin, fmax = np.percentile(floor[:, :2], 1, axis=0), np.percentile(floor[:, :2], 99, axis=0)
    walls = P[(P[:, 2] > z_floor + 0.012) & (P[:, 2] < z_top - 0.015)]
    near = (walls[:, 0] > fmin[0] - 0.07) & (walls[:, 0] < fmax[0] + 0.02) & \
           (walls[:, 1] > fmin[1] - 0.04) & (walls[:, 1] < fmax[1] + 0.04)
    walls = walls[near]
    if len(walls) < 200:
        raise RuntimeError(f"drawer: only {len(walls)} wall points")
    best = None
    for th in np.radians(np.arange(-14, 14.01, 0.25)):
        v = -np.sin(th) * walls[:, 0] + np.cos(th) * walls[:, 1]
        u = np.cos(th) * walls[:, 0] + np.sin(th) * walls[:, 1]
        hv, _ = np.histogram(v, bins=np.arange(v.min() - 0.004, v.max() + 0.006, 0.002))
        hu, _ = np.histogram(u, bins=np.arange(u.min() - 0.004, u.max() + 0.006, 0.002))
        sc = float((hv.astype(float) ** 2).sum() + (hu.astype(float) ** 2).sum())
        if best is None or sc > best[0]:
            best = (sc, th)
    th = best[1]
    ex = np.array([np.cos(th), np.sin(th)])
    ey = np.array([-np.sin(th), np.cos(th)])
    uw, vw = walls[:, :2] @ ex, walls[:, :2] @ ey
    # side walls: two strongest v peaks 0.10-0.20 apart
    bins = np.arange(vw.min() - 0.004, vw.max() + 0.006, 0.002)
    hv, ev = np.histogram(vw, bins=bins)
    cv = 0.5 * (ev[:-1] + ev[1:])
    order = np.argsort(hv)[::-1]
    pair = None
    for i in order[:12]:
        for j in order[:12]:
            if cv[j] - cv[i] > 0.10 and cv[j] - cv[i] < 0.20:
                s = hv[i] + hv[j]
                if pair is None or s > pair[0]:
                    pair = (s, cv[i], cv[j])
    if pair is None:
        # one wall hidden from this view: the drawer floor seen between the walls gives the lateral extent
        vf = floor[:, :2] @ ey
        f_lo, f_hi = float(np.percentile(vf, 2)), float(np.percentile(vf, 98))
        strong = cv[hv >= max(30, 0.3 * hv.max())]
        if 0.09 < f_hi - f_lo < 0.20:
            v_lo, v_hi = f_lo - 0.004, f_hi + 0.004
            for w in strong:                              # snap to a wall seen next to the floor edge
                if abs(w - v_lo) < 0.015:
                    v_lo = float(w)
                if abs(w - v_hi) < 0.015:
                    v_hi = float(w)
            pair = (0, v_lo, v_hi)
        else:
            raise RuntimeError("drawer: side walls not found")
    v_lo, v_hi = pair[1], pair[2]
    v_c = 0.5 * (v_lo + v_hi)
    inside = (vw > v_lo + 0.01) & (vw < v_hi - 0.01)
    # front panel: the lowest-u strong peak of wall points between the side walls
    bu = np.arange(uw[inside].min() - 0.004, uw[inside].max() + 0.006, 0.002)
    hu, eu = np.histogram(uw[inside], bins=bu)
    cu = 0.5 * (eu[:-1] + eu[1:])
    strong = np.where(hu >= max(20, 0.25 * hu.max()))[0]
    k = strong[0]
    psel = inside & (np.abs(uw - cu[k]) < 0.006)
    panel = walls[psel]
    u_df = float(np.percentile(uw[psel], 3)) if psel.sum() > 10 else float(cu[k] - 0.001)
    z_wall = float(np.percentile(panel[:, 2], 98)) if len(panel) > 10 else z_floor + 0.065
    # housing top front edge across the drawer's width
    top = P[np.abs(P[:, 2] - z_top) < 0.005]
    ut, vt = top[:, :2] @ ex, top[:, :2] @ ey
    sel = (vt > v_c - 0.05) & (vt < v_c + 0.05) & (ut > u_df + 0.08)
    if sel.sum() < 30:
        raise RuntimeError("drawer: housing front edge not found")
    u_hf = float(np.percentile(ut[sel], 1.5))
    # floor extent between the walls: back of the visible floor
    uf = floor[:, :2] @ ex
    return {"yaw": float(th), "ex": ex.tolist(), "ey": ey.tolist(), "v_c": float(v_c), "v_lo": float(v_lo),
            "v_hi": float(v_hi), "u_df": u_df, "u_hf": u_hf, "z_top": float(z_top), "z_floor": float(z_floor),
            "z_wall": z_wall, "u_floor_max": float(np.percentile(uf, 99)), "opening": float(u_hf - u_df)}


def box_to_world(dr: dict, u: float, v: float, z: float) -> np.ndarray:
    ex, ey = np.asarray(dr["ex"]), np.asarray(dr["ey"])
    p = u * ex + v * ey
    return np.array([p[0], p[1], z])


# ----------------------------------------------------------------------------- motion
def flip_roll(T: np.ndarray) -> np.ndarray:
    F = T.copy()
    F[:3, 0] = -T[:3, 0]
    F[:3, 1] = -T[:3, 1]
    return F


def camera_height(T: np.ndarray, mount: Any) -> float:
    return float((T @ np.asarray(mount))[2, 3])


def best_reach(kin: dict, cands: list, q_now: Any, mount: Any = None, prefer_cam_up: bool = True,
               extra: list | None = None, cam_down: bool = False) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """First candidate frame (each tried with both rolls, the camera-up roll first) that IK reaches.
    extra: frames (as offsets T_c -> T_extra via callables) that must also be reachable."""
    for T in cands:
        rolls = [T, flip_roll(T)]
        if mount is not None and prefer_cam_up:
            rolls.sort(key=lambda X: (camera_height(X, mount) if cam_down else -camera_height(X, mount)))
        for X in rolls:
            q = solve(kin, X, q_now)
            if q is None:
                continue
            ok = True
            for f in (extra or []):
                if solve(kin, f(X), q) is None:
                    ok = False
                    break
            if ok:
                return X, q
    return None, None


def retime(path: list, n: int, ramp: int = 8) -> list:
    """Resample a joint polyline to about n control steps with a smooth start and a long, slow landing."""
    P = [np.asarray(p, float) for p in path]
    if len(P) < 2:
        return P
    n = max(n, 2 * ramp)
    v = np.ones(n)
    r = min(ramp, n // 2)
    w = (1 - np.cos(np.pi * (np.arange(r) + 0.5) / r)) / 2
    v[:r] = w
    v[n - r:] = w[::-1]
    u = np.cumsum(v) / v.sum() * (len(P) - 1)
    out = []
    for x in u:
        i = min(int(x), len(P) - 2)
        out.append(P[i] + (x - i) * (P[i + 1] - P[i]))
    return out


def clear_offset(arm_id: int) -> None:
    """Each move commands the planned joints; no correction is carried over from earlier moves."""
    _OFF[int(arm_id)] = np.zeros(6)


def move_joint(ctx: Any, targets: dict, max_vel: float = 2.2, settle: bool = True) -> None:
    """targets: {arm_id: q_target}; both arms stream together."""
    tracks = {}
    for a, q in targets.items():
        if q is None:
            continue
        clear_offset(int(a))
        tracks[int(a)] = smooth_joint_move(joints(ctx, int(a)), q, max_vel=max_vel)
    run_dual(ctx, tracks.get(0), tracks.get(1))


def move_line(ctx: Any, kin: dict, arm_id: int, T_end: np.ndarray, step_m: float = 0.004,
              step_deg: float = 2.0, settle: bool = True, other: dict | None = None,
              precise: bool = False) -> bool:
    clear_offset(arm_id)
    q0 = joints(ctx, arm_id)
    path = line_path(kin, q0, T_end, step_m=step_m, step_deg=step_deg)
    if path is None:
        q = solve(kin, T_end, q0)
        if q is None:
            return False
        path = smooth_joint_move(q0, q, max_vel=0.8)
    coarse = densify([q0] + path, 0.06)
    path = retime(coarse, len(coarse) + 8)
    if other:
        a2, p2 = next(iter(other.items()))
        if arm_id == 0:
            run_dual(ctx, path, p2)
        else:
            run_dual(ctx, p2, path)
    else:
        run_path(ctx, arm_id, path)
    if precise:
        ctx.tool("robot.wait_steps", steps=4)
        correct(ctx, {arm_id: path[-1]}, tol=0.004, rounds=1, steps=6)
    return True


def tcp(ctx: Any, kin: dict, arm_id: int) -> np.ndarray:
    return fk(kin, joints(ctx, arm_id))


def grip_width(ctx: Any, arm_id: int) -> float:
    g = ctx.tool("robot.get_gripper", arm_id=arm_id)
    return float(g.get("position", 0.0)) * 0.095


def look_rotation(cam_pos: np.ndarray, target: np.ndarray, up_hint: Any) -> np.ndarray:
    z = target - cam_pos
    z = z / np.linalg.norm(z)
    up = vec(up_hint)
    up = up - (up @ z) * z
    up = up / np.linalg.norm(up)
    y = -up
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def _frames_agree(a: dict, b: dict, cams, tol_m: float = 0.0015) -> bool:
    for name in cams:
        da = np.asarray(camera(a, name)["depth"], dtype=np.float64)[::6, ::6]
        db = np.asarray(camera(b, name)["depth"], dtype=np.float64)[::6, ::6]
        both = (da > 0) & (db > 0) & np.isfinite(da) & np.isfinite(db)
        if both.sum() < 50:
            continue
        if float(np.median(np.abs(da[both] - db[both]))) > tol_m or \
                float(np.mean(np.abs(da[both] - db[both]) > 0.01)) > 0.02:
            return False
    return True


def fresh_obs(ctx: Any, steps: int = 2, cams=("left_wrist", "right_wrist"), tries: int = 6) -> dict:
    """An observation taken after the arms are still: two consecutive frames (a few steps apart) must agree,
    otherwise the newer one may still show the swing."""
    prev = ctx.tool("robot.get_observation")
    for _ in range(tries):
        ctx.tool("robot.wait_steps", steps=int(steps))
        obs = ctx.tool("robot.get_observation")
        if _frames_agree(prev, obs, cams):
            return obs
        prev = obs
    return prev


# ----------------------------------------------------------------------------- debug (development only)
_DBG = os.environ.get("TAPE_DEBUG_DIR", "debug")


def dbg_save(obs: dict, tag: str) -> None:
    """Save the raw camera arrays when debug/ENABLE exists (development aid; no effect on behaviour)."""
    import json as _json
    if not os.path.exists(os.path.join(_DBG, "ENABLE")):
        return
    arrs = {}
    for c in obs.get("cameras") or []:
        n = c["name"]
        arrs[n + "__rgb"] = c["rgb"]
        arrs[n + "__depth"] = c["depth"]
        arrs[n + "__intrinsics"] = c["intrinsics"]
        arrs[n + "__pose"] = np.asarray(_json.dumps(c["pose"]))
    np.savez_compressed(os.path.join(_DBG, f"{tag}_{os.getpid()}.npz"), **arrs)


# ----------------------------------------------------------------------------- looks
def look_candidates(target: Any, mount: Any, dists=(0.24, 0.20, 0.28),
                    dirs=((-0.25, 0.35, 1.0), (-0.45, 0.25, 1.0), (0.0, 0.45, 1.0), (-0.4, 0.0, 1.0)),
                    up_hint=(1.0, 0.0, 0.0)) -> list:
    """Hand poses that put a wrist camera (mount = T_tcp_cam) at distance d along each direction from
    the target, looking at it with image-up toward up_hint."""
    C = vec(target)
    M = np.asarray(mount)
    out = []
    for d in dists:
        for v in dirs:
            v = np.asarray(v, float) / np.linalg.norm(v)
            P = C + d * v
            cam = np.eye(4)
            cam[:3, :3] = look_rotation(P, C, up_hint)
            cam[:3, 3] = P
            out.append(cam @ np.linalg.inv(M))
    return out


def measure_tape(obs: dict, cam: str, center0: Any, search_r: float = 0.075) -> dict:
    """Tape ring lying on the mat: centre, outer/inner radius and top height, from one depth view, against the
    local mat (two tilts + height of the camera corrected on the mat around the ring)."""
    c = camera(obs, cam)
    W, _, _ = cloud(c, 1)
    C0 = np.asarray(center0, float)[:2]
    W = W[np.linalg.norm(W[:, :2] - C0, axis=1) < 0.22]
    T, info = level_correction(W, C0, 0.07, 0.18)
    Wc = apply(T, W)
    d = np.linalg.norm(Wc[:, :2] - C0, axis=1)
    P = Wc[(d < search_r) & (Wc[:, 2] > 0.004) & (Wc[:, 2] < 0.045)]
    if len(P) < 80:
        raise LookupError(f"only {len(P)} points above the mat near {C0.round(3).tolist()}")
    P = P[largest_blob(P, 0.004)]
    ring = ring_from_points(P[:, :2], P[:, :2].mean(0))
    ring["top"] = float(np.percentile(P[:, 2], 97))
    ring["n_points"] = int(len(P))
    ring["mat"] = info
    ring["source"] = cam
    return ring


# ----------------------------------------------------------------------------- placing
def level_pose(T_now: np.ndarray, c_tcp: np.ndarray, n_tcp: np.ndarray, target_c: np.ndarray, ex: np.ndarray,
               yaw_extra: float = 0.0) -> np.ndarray:
    """TCP pose that puts the held ring's centre at target_c with its faces level and the grip point on
    the -ex side of the centre (rotated by yaw_extra about vertical). Of the two ways to level the ring,
    the one that leaves the hand pointing down is used."""
    R = T_now[:3, :3]
    best = None
    for sgn in (1.0, -1.0):
        n_w = sgn * (R @ n_tcp)
        axis = np.cross(n_w, [0, 0, 1.0])
        s = np.linalg.norm(axis)
        ang = np.arctan2(s, n_w[2])
        Ra = np.eye(3) if s < 1e-9 else Rotation.from_rotvec(axis / s * ang).as_matrix()
        R1 = Ra @ R
        d = R1 @ c_tcp
        d[2] = 0.0
        want = np.array([ex[0], ex[1], 0.0])
        yaw = np.arctan2(np.cross(d, want)[2], d @ want) + yaw_extra
        R2 = Rotation.from_rotvec([0, 0, yaw]).as_matrix() @ R1
        score = R2[2, 2]                    # approach z: most negative = pointing down
        if best is None or score < best[0]:
            best = (score, R2)
    R2 = best[1]
    T = np.eye(4)
    T[:3, :3] = R2
    T[:3, 3] = target_c - R2 @ c_tcp
    return T



PLACE_YAWS = (0.0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, np.pi, np.pi - 0.3, np.pi + 0.3)


def place_target(drawer: dict, h: float, r_out: float, u_off: float = 0.095, drop_m: float = 0.010):
    """Ring-centre target in the drawer: on its centre line, u_off behind the front panel, bottom drop_m above
    the floor."""
    # release over the MIDDLE of the visible opening (between the front panel and the housing front), not a fixed
    # distance behind the panel; u_off - 0.11 keeps the alternative targets as shifts around that middle. The ring
    # keeps >= 35 mm from the front wall and >= 20 mm from the housing front.
    lo = 0.012 + r_out + 0.035
    hi = max(lo, float(drawer.get("opening", 0.18)) - r_out - 0.020)
    u_t = drawer["u_df"] + float(np.clip(0.5 * float(drawer.get("opening", 0.18)) + (u_off - 0.11), lo, hi))
    return box_to_world(drawer, u_t, drawer["v_c"], drawer["z_floor"] + drop_m + h / 2), u_t


def transit_height(drawer: dict, h: float, r_out: float, u_far: float, clear_m: float = 0.035) -> float:
    """Ring-centre height for carrying the ring over the drawer: above the drawer walls, and above the housing
    top as well when the ring's far edge (u_far = largest u the ring centre takes) reaches the housing."""
    z = drawer["z_wall"]
    if u_far + r_out + 0.015 > drawer["u_hf"]:
        z = max(z, drawer["z_top"])
    # never carry lower than a fixed safe height above the tallest box (167 mm): a misperceived wall top must not
    # put the ring into the housing on the way over
    return max(z + clear_m + h / 2, 0.215)


def place_poses(T_grasp: np.ndarray, C: np.ndarray, n: np.ndarray, drawer: dict, h: float, r_out: float,
                yaw: float = 0.0, c_start: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """(over-the-drawer pose, release pose) for a hand at T_grasp holding a ring with centre C / normal n."""
    c_tcp = (np.linalg.inv(T_grasp) @ np.r_[C, 1.0])[:3]
    n_tcp = T_grasp[:3, :3].T @ n
    ex = np.asarray(drawer["ex"])
    tgt, u_t = place_target(drawer, h, r_out)
    u_far = u_t          # the ring only comes over the box at the end of the carry, at the target's u
    above = tgt.copy()
    above[2] = transit_height(drawer, h, r_out, u_far)
    return level_pose(T_grasp, c_tcp, n_tcp, above, ex, yaw), level_pose(T_grasp, c_tcp, n_tcp, tgt, ex, yaw)


def move_line_guarded(ctx: Any, kin: dict, arm_id: int, T_end: np.ndarray, step_m: float = 0.004,
                      step_deg: float = 2.0, chunk: int = 3, max_dev_m: float = 0.012) -> tuple[bool, float]:
    """Straight line in short chunks; stop as soon as the hand's own reading falls more than max_dev_m behind
    the commanded pose (something is in the way) instead of pushing on. Returns (completed, deviation)."""
    q0 = joints(ctx, arm_id)
    path = line_path(kin, q0, T_end, step_m=step_m, step_deg=step_deg)
    if path is None:
        return move_line(ctx, kin, arm_id, T_end, step_m=step_m, step_deg=step_deg), 0.0
    path = densify([q0] + path, 0.05)[1:]
    dev = 0.0
    lag = 4                                    # the servo trails the command by a few waypoints while moving
    for k in range(0, len(path), chunk):
        seg = path[k:k + chunk]
        run_path(ctx, arm_id, seg)
        ref = path[max(0, k + len(seg) - 1 - lag)]
        dev = float(np.linalg.norm(fk(kin, ref)[:3, 3] - fk(kin, joints(ctx, arm_id))[:3, 3]))
        if dev > max_dev_m:
            return False, dev
    wait_still(ctx, (arm_id,))
    correct(ctx, {arm_id: path[-1]})
    return True, dev



# ----------------------------------------------------------------------------- simulator state (hybrid profile)
def sim_ring(ctx: Any, n_hint: Any = None):
    """(mid-plane centre, axis) of the tape ring from the simulator; the axis sign follows n_hint."""
    try:
        r = ctx.tool("sim.get_object_pose", object_name="tape")
    except Exception:
        return None
    p = r.get("pose", r)
    T = mat(p)
    n = T[:3, 2].copy()
    if n_hint is not None and n @ vec(n_hint) < 0:
        n = -n
    return T[:3, 3].copy(), n


def sim_held(ctx: Any, arm_id: int):
    """Whether the simulator says this arm is holding the tape (None if it cannot say)."""
    try:
        r = ctx.tool("sim.check_grasp", object_name="tape", arm=int(arm_id))
        return bool(r.get("held"))
    except Exception:
        return None


def sim_pose(ctx: Any, name: str):
    """World position of a scene object from the simulator (None if unavailable)."""
    try:
        r = ctx.tool("sim.get_object_pose", object_name=name)
        return mat(r.get("pose", r))[:3, 3]
    except Exception:
        return None


def _obb(ctx: Any, name: str):
    r = ctx.tool("sim.get_object_obb", object_name=name)["obb"]
    c = vec(r["center"])
    e = vec(r["extent"])
    q = r["orientation"]
    Rm = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    return c, e, Rm


def sim_drawer(ctx: Any) -> dict:
    """The open top drawer from the simulator (hybrid profile): slide axis and opening from the slide joint, the
    drawer body from its oriented box (half extents). Same fields as perceive_drawer; +u = into the housing."""
    arts = ctx.tool("sim.list_articulations")["articulations"]
    sl = next(a for a in arts if "top_drawer_slide" in str(a.get("name")))
    ax = vec(sl["axis"])
    ex = ax[:2] / np.linalg.norm(ax[:2])
    ey = np.array([-ex[1], ex[0]])
    c, e, Rm = _obb(ctx, "top_drawer")
    # the drawer's local x is its travel axis: the half length along it, the half width across
    loc = Rm.T @ np.r_[ex, 0.0]
    k = int(np.argmax(np.abs(loc[:2])))
    half_u, half_v, half_z = float(e[k]), float(e[1 - k]), float(e[2])
    cu, cv = float(c[:2] @ ex), float(c[:2] @ ey)
    u_df = cu - half_u
    # remaining travel to the closed stop: the slide joint's upper limit minus its position (as drawer_gap)
    g = drawer_gap(ctx)
    opening = float(max(0.0, g)) if g is not None else float(max(0.0, -float(sl["position"])))
    cb, eb, _ = _obb(ctx, "drawer_box")
    return {"yaw": float(np.arctan2(ex[1], ex[0])), "ex": ex.tolist(), "ey": ey.tolist(), "v_c": cv,
            "v_lo": cv - half_v, "v_hi": cv + half_v, "u_df": u_df, "u_hf": u_df + opening,
            "z_top": float(cb[2] + eb[2]), "z_floor": float(c[2] - half_z + 0.004), "z_wall": float(c[2] + half_z),
            "u_floor_max": cu + half_u, "opening": opening, "source": "sim"}


def drawer_now(ctx: Any, drawer: dict) -> dict:
    """The survey's drawer estimate, shifted along its own axis by how far the simulator says the drawer slid
    since the survey (an arm can brush it)."""
    d = dict(drawer)
    if "sim_xy" not in drawer:
        return d
    p = sim_pose(ctx, "top_drawer")
    if p is None:
        return d
    ex = np.asarray(drawer["ex"])
    du = float((p[:2] - np.asarray(drawer["sim_xy"])) @ ex)
    d["u_df"] = drawer["u_df"] + du
    d["opening"] = drawer["opening"] - du
    d["moved_m"] = du
    return d


def drawer_gap(ctx: Any):
    """How far the top drawer is still open [m], from the simulator's slide joint (None if unavailable)."""
    try:
        r = ctx.tool("sim.get_object_joints", object_name="drawer_box")
    except Exception:
        return None
    for j in r.get("joints", []):
        if "top_drawer_slide" in str(j.get("name")):
            lo, hi = j.get("limits", [0.0, 0.0])
            return float(hi) - float(j.get("position", 0.0))
    return None


def rot_from_to(a: Any, b: Any) -> np.ndarray:
    """Smallest rotation taking direction a to direction b."""
    a = vec(a) / np.linalg.norm(vec(a))
    b = vec(b) / np.linalg.norm(vec(b))
    ax = np.cross(a, b)
    s = np.linalg.norm(ax)
    if s < 1e-9:
        return np.eye(3)
    return Rotation.from_rotvec(ax / s * np.arctan2(s, float(a @ b))).as_matrix()
