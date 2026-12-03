"""Shared geometry / motion helpers for the plate-in-rack graph (vision only)."""
import logging
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

log = logging.getLogger("plib")


# ------------------------------------------------------------------ poses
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
    return np.asarray(pose, dtype=np.float64).reshape(4, 4)


def pose(m: np.ndarray) -> dict:
    x, y, z, w = Rotation.from_matrix(m[:3, :3]).as_quat()
    p = m[:3, 3]
    return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
            "rotation": {"w": float(w), "x": float(x), "y": float(y), "z": float(z)}}


def frame(R: np.ndarray, p: Any) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = vec(p)
    return m


def pose_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    dp = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return dp, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def tcp_rot(approach: Any, close: Any) -> np.ndarray:
    """TCP rotation: local z = approach, local y = jaw close axis (measured on this hand)."""
    z = vec(approach)
    z = z / np.linalg.norm(z)
    y = vec(close)
    y = y - (y @ z) * z
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


# ------------------------------------------------------------------ observation
def camera(obs: dict, name: str) -> dict:
    cams = (obs or {}).get("cameras") or []
    if isinstance(cams, dict):
        cams = [dict(v, name=k) for k, v in cams.items()]
    for c in cams:
        if c.get("name") == name:
            return c
    raise ValueError(f"no camera {name!r} in observation")


def cam_matrix(cam: dict) -> np.ndarray:
    if cam.get("pose_mat") is not None:
        return np.asarray(cam["pose_mat"], dtype=np.float64)
    return mat(cam["pose"])


def cloud(cam: dict, stride: int = 1):
    """World points (H,W,3), rgb (H,W,3), valid mask (H,W), camera range (H,W)."""
    dep = np.asarray(cam["depth"], dtype=np.float64)[::stride, ::stride]
    rgb = np.asarray(cam["rgb"])[::stride, ::stride]
    K = np.asarray(cam["intrinsics"], dtype=np.float64)
    T = cam_matrix(cam)
    h, w = dep.shape
    u, v = np.meshgrid(np.arange(w) * stride, np.arange(h) * stride)
    x = (u - K[0, 2]) / K[0, 0] * dep
    y = (v - K[1, 2]) / K[1, 1] * dep
    pc = np.stack([x, y, dep], -1)
    P = pc @ T[:3, :3].T + T[:3, 3]
    ok = np.isfinite(dep) & (dep > 0.03) & (dep < 2.5)
    return P, rgb, ok, np.linalg.norm(pc, axis=-1)


def arm_state(obs: dict, arm_id: int) -> dict:
    return (obs.get("arms") or [])[arm_id]


def saturation(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255.0
    mx, mn = c.max(-1), c.min(-1)
    return np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)


# ------------------------------------------------------------------ surfaces
def fit_plane(pts: np.ndarray, iters: int = 4, tol: float = 0.004):
    """Iterated trimmed SVD plane; returns (point, normal(up), inlier mask)."""
    keep = np.ones(len(pts), bool)
    n = np.array([0.0, 0.0, 1.0])
    c = pts.mean(0)
    for _ in range(iters):
        q = pts[keep]
        if len(q) < 20:
            break
        c = q.mean(0)
        _, _, vt = np.linalg.svd(q - c, full_matrices=False)
        n = vt[2]
        if n[2] < 0:
            n = -n
        d = (pts - c) @ n
        spread = 1.4826 * np.median(np.abs(d[keep]))
        keep = np.abs(d) < max(tol, 2.5 * spread)
    return c, n, keep


def mat_plane(P: np.ndarray, ok: np.ndarray, region=None):
    """The mat (lowest strong height peak) as a plane."""
    pts = P[ok]
    if region is not None:
        x0, x1, y0, y1 = region
        sel = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)
        pts = pts[sel]
    pts = pts[(pts[:, 2] > -0.06) & (pts[:, 2] < 0.06)]
    if len(pts) < 200:
        return np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    hist, edges = np.histogram(pts[:, 2], bins=60, range=(-0.06, 0.06))
    strong = np.nonzero(hist >= 0.3 * hist.max())[0]
    b = strong[0]
    while b + 1 < len(hist) and hist[b + 1] > hist[b]:
        b += 1
    z0 = 0.5 * (edges[b] + edges[b + 1])
    near = pts[np.abs(pts[:, 2] - z0) < 0.012]
    if len(near) > 20000:
        near = near[:: len(near) // 20000 + 1]
    c, n, _ = fit_plane(near, tol=0.003)
    if n[2] < 0.97:          # implausibly tilted; fall back to a level plane
        return np.array([0.0, 0.0, z0]), np.array([0.0, 0.0, 1.0])
    return c, n


def heights(P: np.ndarray, c: np.ndarray, n: np.ndarray) -> np.ndarray:
    return (P - c) @ n


def fit_circle(xy: np.ndarray):
    """Kasa algebraic circle fit; returns centre(2), radius."""
    A = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = np.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-9))
    return np.array([cx, cy]), float(r)


# ------------------------------------------------------------------ motion
def waypoints(traj: Any) -> list:
    wps = (traj or {}).get("waypoints") or []
    return [np.asarray(w.get("positions") if isinstance(w, dict) else w, dtype=np.float64) for w in wps]


def bounded(traj: Any, step: float, start: np.ndarray | None = None, min_n: int = 2) -> dict:
    """Resample a joint trajectory so no joint moves more than ``step`` rad between waypoints,
    with a smooth (cosine) speed profile over the whole path."""
    wps = waypoints(traj)
    if start is not None:
        wps = [np.asarray(start, dtype=np.float64)] + wps
    if len(wps) < 2:
        return traj
    seg = [float(np.max(np.abs(b - a))) for a, b in zip(wps[:-1], wps[1:])]
    total = float(sum(seg))
    if total < 1e-6:
        return {**traj, "waypoints": [{"positions": wps[-1].tolist()}]}
    n = max(int(np.ceil(total / step * 1.35)), 2, int(min_n))       # cosine profile peaks at ~1.57x mean
    s = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n + 1)[1:])
    cum = np.concatenate([[0.0], np.cumsum(seg)]) / total
    out = []
    for si in s:
        k = int(np.clip(np.searchsorted(cum, si) - 1, 0, len(seg) - 1))
        f = 0.0 if seg[k] < 1e-9 else (si - cum[k]) / (cum[k + 1] - cum[k])
        out.append(wps[k] + (wps[k + 1] - wps[k]) * float(np.clip(f, 0, 1)))
    return {**traj, "waypoints": [{"positions": q.tolist()} for q in out]}


def plan(ctx, kind: str, target: np.ndarray, arm_id: int, n: int = 20) -> dict:
    try:
        if kind == "joint":
            r = ctx.tool("motion.plan_joint", pose=pose(target), arm_id=arm_id, orientation="lock",
                         num_waypoints=int(n))
        else:
            r = ctx.tool("motion.plan_linear", end=pose(target), arm_id=arm_id, orientation="lock",
                         num_waypoints=int(n))
    except Exception as exc:  # a refusal is a pose this arm cannot take
        return {"planned": False, "reason": str(exc)[:200]}
    return r if isinstance(r, dict) else {"planned": False, "reason": "bad plan"}


LIMITS = {"lower": [-2.618, 0.0, 0.0, -1.5708, -1.5708, -2.0944], "upper": [3.0543, 3.65, 3.6652, 1.5708, 1.5708, 2.0944]}


def plan_ok(p: dict, max_pos: float = 0.004, max_rot_deg: float = 2.0, limits=LIMITS, margin_deg: float = 5.0):
    if not p.get("planned", True) or not p.get("trajectory"):
        return False, f"not planned ({p.get('reason', '')})"
    perr = float(p.get("position_error_m", 0.0) or 0.0)
    rerr = float(np.degrees(float(p.get("rotation_error_rad", 0.0) or 0.0)))
    if perr > max_pos or rerr > max_rot_deg:
        return False, f"IK lands {perr * 1000:.1f} mm / {rerr:.1f} deg off"
    if limits is not None:
        lo, hi = np.asarray(limits["lower"]), np.asarray(limits["upper"])
        m = np.radians(margin_deg)
        wps = waypoints(p.get("trajectory"))
        for q in wps[-1:]:          # the target configuration (paths start wherever the arm is)
            k = min(len(q), len(lo))
            bad = np.nonzero((q[:k] < lo[:k] + m) | (q[:k] > hi[:k] - m))[0]
            if len(bad):
                return False, f"path within {margin_deg:.0f} deg of joint {int(bad[0]) + 1} limit"
    return True, ""


def joints(ctx, arm_id: int) -> np.ndarray:
    obs_arm = ctx.tool("robot.forward_kinematics", arm_id=arm_id)
    q = obs_arm.get("current_joints") or obs_arm.get("joints") or obs_arm.get("q")
    return np.asarray(q, dtype=np.float64)


def path_len(p: dict) -> float:
    w = waypoints(p.get("trajectory"))
    return float(sum(np.max(np.abs(b - a)) for a, b in zip(w[:-1], w[1:]))) if len(w) > 1 else 0.0


def execute(ctx, p: dict, arm_id: int, step: float, min_n: int = 2) -> dict:
    """Stream the waypoints one control step each; never wait long on a waypoint (a loaded or
    biased arm can sit a hair outside the default tolerance and the executor would wait it out)."""
    return ctx.tool("robot.execute_trajectory", trajectory=bounded(p.get("trajectory"), step, min_n=min_n), arm_id=arm_id,
                    tolerance=0.25, max_steps_per_waypoint=1)


MAX_SETTLE = 4   # v1: arm settle holds capped (long still holds are hidden timers a policy cannot see)


def wait_still(ctx, arm_id: int, tol_m: float = 0.0005, tol_deg: float = 0.2, chunk: int = 2,
               max_steps: int = 30) -> int:
    max_steps = min(int(max_steps), MAX_SETTLE)
    prev = mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))
    waited = 0
    while waited < max_steps:
        ctx.tool("robot.wait_steps", steps=int(chunk))
        waited += chunk
        cur = mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))
        dp, da = pose_err(prev, cur)
        if dp < tol_m and da < tol_deg:
            return waited
        prev = cur
    return waited


def ee(ctx, arm_id: int) -> np.ndarray:
    return mat(ctx.tool("robot.get_ee_pose", arm_id=arm_id))


def move(ctx, target: np.ndarray, arm_id: int, kind: str = "joint", step: float = 0.06, n: int = 20,
         max_pos: float = 0.004, max_rot: float = 2.0, limits=None, settle: bool = True,
         lin_speed: float = 0.0) -> tuple[bool, str]:
    """lin_speed > 0 caps the TCP speed (m/s at 20 Hz) of the move by its straight-line length."""
    p = plan(ctx, kind, target, arm_id, n)
    ok, why = plan_ok(p, max_pos, max_rot, limits)
    if not ok:
        return False, why
    min_n = 2
    if lin_speed > 0:
        here = ee(ctx, arm_id)
        min_n = int(np.ceil(np.linalg.norm(here[:3, 3] - target[:3, 3]) / (lin_speed / 20.0) * 1.35))
    execute(ctx, p, arm_id, step, min_n=min_n)
    if settle:
        wait_still(ctx, arm_id)
    return True, ""
