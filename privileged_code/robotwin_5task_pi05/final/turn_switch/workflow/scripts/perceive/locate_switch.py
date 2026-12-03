"""Locate the switch and the raised end of its rocker from the fixed cameras' depth.

The switch is the only thing standing above the table in front of the robots. Its points are taken from the
head and front cameras (metric depth, calibrated poses), the face it presents to the robots is the dominant
vertical plane whose outward normal points toward the robot side, and the rocker's raised end is the part of the
switch that stands furthest out of that face. Pressing that end (along the face's inward normal) rocks the switch
to its other end.

Everything here is camera geometry: no simulator state is read.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    face_center: dict[str, float]
    face_normal: dict[str, float]
    press_point: dict[str, float]
    raised_out_m: float
    face_out_m: float
    rocker_dir: dict[str, float]
    arm_id: int
    num_points: int
    evidence: str


def _v3(a: np.ndarray) -> dict[str, float]:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _cams(observation: dict[str, Any]) -> list[dict[str, Any]]:
    cams = observation.get("cameras") or []
    if isinstance(cams, dict):
        cams = [dict(v, name=k) for k, v in cams.items()]
    return cams


def _pose_matrix(cam: dict[str, Any]) -> np.ndarray:
    if cam.get("pose_mat") is not None:
        return np.asarray(cam["pose_mat"], dtype=np.float64)
    p = cam["pose"]
    m = np.eye(4)
    r, t = p["rotation"], p["position"]
    m[:3, :3] = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    m[:3, 3] = [t["x"], t["y"], t["z"]]
    return m


def world_points(cam: dict[str, Any], zmax: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """World points of one camera's depth, and the (u, v) pixel of each."""
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    vs, us = np.nonzero(np.isfinite(depth) & (depth > 0.05) & (depth < zmax))
    z = depth[vs, us]
    p = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=1)
    m = _pose_matrix(cam)
    return p @ m[:3, :3].T + m[:3, 3], np.stack([us, vs], axis=1)


def _compact(P: np.ndarray, radius_m: float) -> np.ndarray:
    """Centre of the one compact object in P (iterated median)."""
    c = np.median(P, axis=0)
    for _ in range(3):
        keep = np.linalg.norm(P - c, axis=1) < radius_m
        c = np.median(P[keep], axis=0)
    return c


def switch_points(observation: dict[str, Any], cameras: tuple[str, ...], volume: Any,
                  radius_m: float, border_px: int = 3) -> tuple[np.ndarray, list[str]]:
    """The switch's points from every camera that sees all of it.

    A camera whose image border cuts the switch (the front camera, for switches near the ends of their range) is
    dropped when another camera sees it whole: half a rocker would bias where its raised end looks to be."""
    (x0, x1), (y0, y1), (z0, z1) = volume
    parts = []
    for cam in _cams(observation):
        if cam.get("name") not in cameras or cam.get("depth") is None:
            continue
        P, uv = world_points(cam)
        m = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > z0) & (P[:, 2] < z1)
        h, w = np.asarray(cam["depth"]).shape
        parts.append((cam.get("name"), P[m], uv[m], w, h))
    if not parts or sum(len(q[1]) for q in parts) == 0:
        return np.zeros((0, 3)), []
    c = _compact(np.concatenate([q[1] for q in parts], axis=0), radius_m)
    whole, cut = [], []
    for name, P, uv, w, h in parts:
        near = np.linalg.norm(P - c, axis=1) < radius_m
        if not near.any():
            continue
        u, v = uv[near, 0], uv[near, 1]
        edge = (u < border_px) | (u >= w - border_px) | (v < border_px) | (v >= h - border_px)
        (cut if edge.sum() > 5 else whole).append((name, P[near]))
    use = whole or cut
    return np.concatenate([q[1] for q in use], axis=0), [q[0] for q in use]


def _best_vertical_plane(P: np.ndarray, facing: np.ndarray, cos_max: float, tol: float, rng: np.random.Generator,
                         iters: int, perpendicular_to: np.ndarray | None = None):
    """RANSAC over vertical planes through two sampled points whose outward normal is within the cone around
    ``facing`` (and, with ``perpendicular_to``, within ~15 deg of perpendicular to that normal), refined by a
    horizontal PCA of the inlier footprint. Returns (centre, normal, inliers) or None."""
    best = None
    n_pts = len(P)
    for _ in range(iters):
        a, b = P[rng.choice(n_pts, 2, replace=False)]
        d = b[:2] - a[:2]
        nd = np.linalg.norm(d)
        if nd < 0.01:
            continue
        n = np.array([-d[1], d[0], 0.0]) / nd
        if n @ facing < 0:
            n = -n
        if n @ facing < cos_max or (perpendicular_to is not None and abs(n @ perpendicular_to) > 0.26):
            continue
        cnt = int((np.abs((P - a) @ n) < tol).sum())
        if best is None or cnt > best[0]:
            best = (cnt, a, n)
    if best is None:
        return None
    _, a, n = best
    Q = P[np.abs((P - a) @ n) < tol]
    xy = Q[:, :2] - Q[:, :2].mean(axis=0)
    along = np.linalg.eigh(xy.T @ xy)[1][:, 1]
    n2 = np.array([-along[1], along[0], 0.0])
    if n2 @ facing < 0:
        n2 = -n2
    c = Q.mean(axis=0)
    return c, n2, int((np.abs((P - c) @ n2) < tol).sum())


def face_normal(P: np.ndarray, facing: np.ndarray, max_dev_deg: float, tol: float, rng: np.random.Generator,
                iters: int = 400, ambiguous_deg: float = 38.0) -> tuple[np.ndarray, np.ndarray, int, str]:
    """The face the switch presents: a vertical plane whose outward normal is within max_dev_deg of ``facing``.

    The switch is turned at most 45 deg from facing the robots, so its face normal is within 45 deg of -y and a
    box's side wall is at least 45 deg off. When the plane with the most inliers is more than ``ambiguous_deg`` off
    (a deep housing's side wall can out-count its face when the switch is turned ~45 deg), the best plane
    perpendicular to it is a second candidate, and the one whose normal is closer to ``facing`` is the face."""
    cos_max = np.cos(np.radians(max_dev_deg))
    first = _best_vertical_plane(P, facing, cos_max, tol, rng, iters)
    if first is None:
        raise ValueError("no vertical plane facing the robots")
    def dev(n: np.ndarray) -> float:
        return float(np.degrees(np.arccos(np.clip(n @ facing, -1.0, 1.0))))

    cands = [first]
    if dev(first[1]) > ambiguous_deg:
        second = _best_vertical_plane(P, facing, cos_max, tol, rng, iters, perpendicular_to=first[1])
        if second is not None and second[2] >= 0.15 * first[2] and abs(second[1] @ first[1]) < 0.17:
            cands.append(second)

    why = "; ".join(f"{dev(n):.1f} deg off, {k} inliers" for _, n, k in cands)
    c, n, k = min(cands, key=lambda t: dev(t[1]))
    return c, n, k, why


def run(
    ctx: NodeContext,
    observation: dict[str, Any] | None = None,
    cameras: Any = ("head_camera", "front_camera"),
    volume: Any = ((-0.42, 0.42), (-0.15, 0.3), (0.755, 1.05)),
    radius_m: float = 0.13,
    facing: Any = (0.0, -1.0, 0.0),
    max_dev_deg: float = 50.0,
    plane_tol_m: float = 0.003,
    raised_fraction: float = 0.45,
    min_points: int = 300,
    seed: int = 0,
    reference_point: dict[str, float] | None = None,
    reference_dir: dict[str, float] | None = None,
    reference_out_m: float | None = None,
    flipped_ratio: float = 0.6,
    flipped_shift_m: float = 0.005,
) -> Output:
    """Find the switch's face and its rocker's raised end.

    With ``reference_point``/``reference_dir``/``reference_out_m`` (where the raised end was, which way it leaned
    and how high it stood before a press) the route instead says whether the rocker went over: ``flipped`` when
    the raised end has moved at least ``flipped_shift_m`` to the other side (against ``reference_dir``) and stands
    at least ``flipped_ratio`` of the height it stood before, else ``not_flipped``."""
    if observation is None:
        observation = ctx.tool("robot.get_observation")
    P, used = switch_points(observation, tuple(cameras), volume, radius_m)
    if len(P) < min_points:
        return _none(f"{len(P)} switch points (need {min_points})", len(P))
    f = np.asarray(facing, dtype=np.float64)
    f /= np.linalg.norm(f)
    rng = np.random.default_rng(seed)
    c, n, n_face, face_why = face_normal(P, f, max_dev_deg, plane_tol_m, rng)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(-n, up)
    out = (P - c) @ n
    s = (P - c) @ right
    h = P[:, 2] - c[2]
    # the face: points within the plane band; its centre in (right, up)
    face = np.abs(out) < plane_tol_m
    fc = c + np.median(s[face]) * right + np.median(h[face]) * up
    # the raised end: what stands out of the face the most
    top = float(np.percentile(out, 99.5))
    base = float(np.percentile(out[out > -plane_tol_m], 5))
    proud = out > max(plane_tol_m, base + 0.0015)
    if proud.sum() < 20:
        return _none(f"nothing stands out of the face (top {1000 * top:.1f} mm)", len(P))
    thr = top - raised_fraction * (top - float(np.percentile(out[proud], 5)))
    raised = out > thr
    pp = P[raised].mean(axis=0)
    pr = P[proud].mean(axis=0)
    # the rocker tilts about one axis lying in the face: report the raised end's side along the face's up or
    # right axis, whichever it leans along more
    d_up, d_right = float((pp - pr) @ up), float((pp - pr) @ right)
    rd = (np.sign(d_up) * up) if abs(d_up) >= abs(d_right) else (np.sign(d_right) * right)
    arm_id = 0 if n[0] < 0 else 1
    evidence = (f"{len(P)} pts from {'+'.join(used)}, face {n_face} inliers normal {np.round(n, 3).tolist()} "
                f"({face_why}), proud {int(proud.sum())}, "
                f"raised {int(raised.sum())} pts top {1000 * top:.1f} mm out of face, press at "
                f"{np.round(pp, 3).tolist()} (dir {np.round(rd, 2).tolist()}), arm {arm_id}")
    route = "found"
    if reference_point is not None and reference_dir is not None:
        ref = np.array([reference_dir["x"], reference_dir["y"], reference_dir["z"]], dtype=np.float64)
        p0 = np.array([reference_point["x"], reference_point["y"], reference_point["z"]], dtype=np.float64)
        shift = float((pp - p0) @ ref)
        ratio = top / max(float(reference_out_m or 0.0), 1e-6)
        route = "flipped" if (shift < -float(flipped_shift_m) and ratio >= flipped_ratio) else "not_flipped"
        evidence += (f"; vs before: raised end moved {1000 * shift:.1f} mm along its old lean, height ratio "
                     f"{ratio:.2f} -> {route}")
    log.info("switch", extra={"data": {"evidence": evidence}})
    return {
        "route": route,
        "face_center": _v3(fc),
        "face_normal": _v3(n),
        "press_point": _v3(pp),
        "raised_out_m": top,
        "face_out_m": 0.0,
        "rocker_dir": _v3(rd),
        "arm_id": arm_id,
        "num_points": int(len(P)),
        "evidence": evidence,
    }


def _none(why: str, n: int) -> Output:
    log.info("switch not found", extra={"data": {"why": why}})
    z = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {"route": "not_found", "face_center": z, "face_normal": z, "press_point": z, "raised_out_m": 0.0,
            "face_out_m": 0.0, "rocker_dir": z, "arm_id": -1, "num_points": n, "evidence": why}
