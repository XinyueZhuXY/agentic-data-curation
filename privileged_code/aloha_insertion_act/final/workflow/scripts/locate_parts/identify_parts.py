"""Tell the peg from the socket among the height blobs and re-fit each one from its top face.

``perceive_by_height`` returns every blob standing above the fitted table. The
two parts differ by geometry alone: the peg stands ~20 mm, the socket ~44 mm,
both ~120 mm long. Each part's footprint is then re-measured from the depth
points of its TOP FACE only (a narrow band just under the blob's top height),
fused over several fixed cameras: a top face is sampled inside its true outline,
so the middle of its extent is the part's centre, whereas side-face and
boundary pixels smear a blob outward by up to ~1 cm. The long axis comes from
the same points. Colour is reported for the record only.

The arm whose base is nearer takes each part (ties broken by x: the part on
the left goes to the left arm). Nothing here reads simulator state.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    peg: dict[str, Any]
    socket: dict[str, Any]
    peg_arm: int
    socket_arm: int
    table_z: float
    evidence: str


def _vec(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _world_points(cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0) & (depth < 5.0)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    if cam.get("pose_mat") is not None:
        m = np.asarray(cam["pose_mat"], dtype=np.float64)
    else:
        p = cam["pose"]
        m = np.eye(4)
        q = p["rotation"]
        m[:3, :3] = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
        m[:3, 3] = _vec(p["position"])
    return pc @ m[:3, :3].T + m[:3, 3], valid


def _classify(c: dict[str, Any], spec: dict[str, Any]) -> bool:
    return (spec["height"][0] <= c["height_m"] <= spec["height"][1]
            and spec["length"][0] <= c["length_m"] <= spec["length"][1]
            and spec["width"][0] <= c["width_m"] <= spec["width"][1])


def _refit(pts: np.ndarray, rgb: np.ndarray, n: np.ndarray, p0: np.ndarray, top_h: float) -> dict[str, Any]:
    """Footprint of one top face: centre, long axis, length, width."""
    ref = np.array([1.0, 0.0, 0.0])
    e1 = ref - (ref @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    uv = np.stack([(pts - p0) @ e1, (pts - p0) @ e2], axis=1)
    c2 = uv.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((uv - c2).T))
    major = evecs[:, 1]
    if major[0] < 0:
        major = -major
    minor = np.array([-major[1], major[0]])
    a = (uv - c2) @ major
    b = (uv - c2) @ minor
    a_lo, a_hi = np.percentile(a, [0.5, 99.5])
    b_lo, b_hi = np.percentile(b, [0.5, 99.5])
    mid = c2 + major * 0.5 * (a_lo + a_hi) + minor * 0.5 * (b_lo + b_hi)
    axis = major[0] * e1 + major[1] * e2
    top_point = p0 + mid[0] * e1 + mid[1] * e2
    centre = top_point + (top_h * 0.5) * n
    col = rgb.mean(axis=0) if len(rgb) else np.zeros(3)
    return {
        "center": [float(v) for v in centre],
        "top_center": [float(v) for v in top_point + top_h * n],
        "axis": [float(v) for v in axis],
        "yaw_deg": float(np.degrees(np.arctan2(axis[1], axis[0]))),
        "length_m": float(a_hi - a_lo),
        "width_m": float(b_hi - b_lo),
        "height_m": float(top_h),
        "n_points": int(len(pts)),
        "mean_rgb": [float(v) for v in col],
    }


def run(
    ctx: NodeContext,
    cameras: Any,
    candidates: list,
    plane_point: Any,
    plane_normal: Any,
    fuse_cameras: list | None = None,
    peg_spec: dict[str, Any] | None = None,
    socket_spec: dict[str, Any] | None = None,
    top_band_m: float = 0.004,
    roi_radius_m: float = 0.10,
    arm_bases: list | None = None,
    agree_m: float = 0.006,
) -> Output:
    peg_spec = peg_spec or {"height": [0.012, 0.030], "length": [0.08, 0.17], "width": [0.008, 0.045]}
    socket_spec = socket_spec or {"height": [0.032, 0.060], "length": [0.08, 0.17], "width": [0.025, 0.075]}
    fuse_cameras = fuse_cameras or ["top", "angle"]
    arm_bases = arm_bases or [[-0.469, 0.5, 0.0], [0.469, 0.5, 0.0]]
    p0 = _vec(plane_point)
    n = _vec(plane_normal)
    n /= np.linalg.norm(n)
    cands = list(candidates or [])
    pegs = [c for c in cands if _classify(c, peg_spec)]
    socks = [c for c in cands if _classify(c, socket_spec)]
    summary = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k != "center"}
               | {"center": [round(c["center"][k], 4) for k in "xyz"]} for c in cands]
    if not pegs or not socks:
        raise RuntimeError(f"identify: need one peg-sized and one socket-sized blob, got {len(pegs)} peg / "
                           f"{len(socks)} socket among {len(cands)} candidates: {summary}")
    peg_c = max(pegs, key=lambda c: c["n_points"] if "n_points" in c else c["length_m"])
    sock_c = max(socks, key=lambda c: c["n_points"] if "n_points" in c else c["length_m"])

    cams = cameras if isinstance(cameras, list) else list((cameras or {}).values())
    by_name = {c.get("name"): c for c in cams}
    frames = []
    for name in fuse_cameras:
        cam = by_name.get(name)
        if cam is None:
            continue
        world, valid = _world_points(cam)
        height = np.where(valid, (world - p0) @ n, np.nan)
        frames.append((name, world, valid, height, np.asarray(cam["rgb"], dtype=np.float64)))

    parts: dict[str, Any] = {}
    for role, cand in (("peg", peg_c), ("socket", sock_c)):
        c0 = _vec(cand["center"])
        top_h = float(cand["height_m"])
        per_cam = {}
        all_pts, all_rgb = [], []
        for name, world, valid, height, rgb in frames:
            d = world - c0
            d -= (d @ n)[..., None] * n
            m = valid & (np.abs(height - top_h) <= top_band_m) & (np.linalg.norm(d, axis=-1) <= roi_radius_m)
            if m.sum() < 15:
                continue
            pts = world[m]
            # snap the band to the face's own height (median), then keep that face only
            h_face = float(np.median(height[m]))
            m2 = m & (np.abs(height - h_face) <= 0.0025)
            pts, cols = world[m2], rgb[m2]
            per_cam[name] = _refit(pts, cols, n, p0 + 0.0 * n, h_face)
            all_pts.append(pts)
            all_rgb.append(cols)
        if not per_cam:
            raise RuntimeError(f"identify: no top-face points for the {role} near {c0.round(3).tolist()}")
        fused = _refit(np.concatenate(all_pts), np.concatenate(all_rgb), n, p0,
                       float(np.median([v["height_m"] for v in per_cam.values()])))
        # the face's own points carry the top height; centre = top centre minus half the height
        fused["center"] = [float(v) for v in _vec(fused["top_center"]) - 0.5 * fused["height_m"] * n]
        spread = max(float(np.linalg.norm(_vec(v["top_center"])[:2] - _vec(fused["top_center"])[:2]))
                     for v in per_cam.values())
        fused["camera_spread_m"] = spread
        fused["per_camera"] = {k: {"center": [round(x, 4) for x in v["center"]], "yaw_deg": round(v["yaw_deg"], 2),
                                   "length_m": round(v["length_m"], 4), "width_m": round(v["width_m"], 4),
                                   "n": v["n_points"]} for k, v in per_cam.items()}
        fused["blob"] = {"center": [round(cand["center"][k], 4) for k in "xyz"], "length_m": cand["length_m"],
                         "width_m": cand["width_m"], "height_m": cand["height_m"]}
        parts[role] = fused

    bases = [np.asarray(b, dtype=np.float64) for b in arm_bases]

    def nearest(p):
        return int(np.argmin([np.linalg.norm(_vec(p["center"])[:2] - b[:2]) for b in bases]))

    peg_arm, socket_arm = nearest(parts["peg"]), nearest(parts["socket"])
    if peg_arm == socket_arm:
        left_is_peg = parts["peg"]["center"][0] < parts["socket"]["center"][0]
        peg_arm, socket_arm = (0, 1) if left_is_peg else (1, 0)
    table_z = float(p0 @ n)
    ev = (f"peg at {np.round(parts['peg']['center'], 4).tolist()} yaw {parts['peg']['yaw_deg']:.1f} deg "
          f"({parts['peg']['length_m'] * 1000:.0f}x{parts['peg']['width_m'] * 1000:.0f}x"
          f"{parts['peg']['height_m'] * 1000:.0f} mm, cams agree to {parts['peg']['camera_spread_m'] * 1000:.1f} mm) -> arm {peg_arm}; "
          f"socket at {np.round(parts['socket']['center'], 4).tolist()} yaw {parts['socket']['yaw_deg']:.1f} deg "
          f"({parts['socket']['length_m'] * 1000:.0f}x{parts['socket']['width_m'] * 1000:.0f}x"
          f"{parts['socket']['height_m'] * 1000:.0f} mm, cams agree to {parts['socket']['camera_spread_m'] * 1000:.1f} mm) -> arm {socket_arm}")
    log.info("identify", extra={"data": {"peg": parts["peg"], "socket": parts["socket"], "candidates": summary}})
    if max(parts["peg"]["camera_spread_m"], parts["socket"]["camera_spread_m"]) > agree_m:
        log.warning("cameras disagree", extra={"data": {"peg": parts["peg"]["camera_spread_m"],
                                                        "socket": parts["socket"]["camera_spread_m"]}})
    return {"route": "found", "peg": parts["peg"], "socket": parts["socket"], "peg_arm": peg_arm,
            "socket_arm": socket_arm, "table_z": table_z, "evidence": ev}
