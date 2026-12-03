"""Locate the stove (top face, knob, burner) and the moka pot in the fixed scene camera.

Every pose comes from the agentview RGB-D frame: each pixel is back-projected to
the robot-base frame and given a height above the support plane fitted by
``perceive_support``. The stove is the flat ~19 cm square standing 2-3.5 cm
above the table on the +y side of the bench; its knob is the tall dark lever
(3.7-7 cm) in front of (robot side of) that square; the moka pot is the only
thing standing more than 7 cm tall near the middle of the bench, and its lid
knob is its highest point, which sits on the pot's vertical axis.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    lever_yaw_deg: float
    pot_center: dict
    pot_top_z: float
    pot_y_extent: list
    stove_center: dict
    stove_top_z: float
    knob_center: dict
    knob_top_z: float
    burner_center: dict
    table_z: float
    evidence: str


def _v3(a) -> dict:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _vec(v) -> np.ndarray:
    if isinstance(v, dict):
        return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(3)


def _world_points(cam: dict) -> np.ndarray:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    pts = np.stack([(us - k[0, 2]) * depth / k[0, 0], (vs - k[1, 2]) * depth / k[1, 1], depth], -1)
    r, p = cam["pose"]["rotation"], cam["pose"]["position"]
    rot = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    world = pts @ rot.T + np.array([p["x"], p["y"], p["z"]])
    valid = np.isfinite(depth) & (depth > 0)
    return world.reshape(-1, 3), valid.reshape(-1)


def run(
    ctx: NodeContext,
    cameras: Any,
    plane_point: Any,
    plane_normal: Any,
    camera_name: str = "agentview",
    stove_square_m: float = 0.19,
    knob_offset_m: float = 0.15,
) -> Output:
    cams = list(cameras.values()) if isinstance(cameras, dict) else list(cameras)
    cam = next(c for c in cams if c.get("name") == camera_name)
    P, valid = _world_points(cam)
    p0, n = _vec(plane_point), _vec(plane_normal)
    n /= np.linalg.norm(n)
    H = (P - p0) @ n
    table_z = float(p0[2])
    bench = valid & (P[:, 0] > 0.25) & (P[:, 0] < 1.05) & (np.abs(P[:, 1]) < 0.5)

    # --- moka pot: the tall thing in the middle of the bench; lid knob = highest points
    pot = bench & (H > 0.07) & (H < 0.25) & (np.abs(P[:, 1]) < 0.16) & (P[:, 0] > 0.5)
    if pot.sum() < 200:
        raise RuntimeError(f"moka pot not found: only {int(pot.sum())} px stand 7-25 cm tall mid-bench")
    pot_top = float(np.percentile(H[pot], 99.5))
    lid = pot & (H > pot_top - 0.012)
    pot_xy = P[lid, :2].mean(axis=0)
    pot_y_ext = np.percentile(P[pot, 1], [1, 99])

    # --- stove: flat square 2-3.5 cm above the table on the +y side
    st = bench & (H > 0.019) & (H < 0.034) & (P[:, 1] > 0.06)
    if st.sum() < 500:
        raise RuntimeError(f"stove top not found: {int(st.sum())} px in the 19-34 mm band on the +y side")
    ys = np.percentile(P[st, 1], [1, 99])
    xs_far = float(np.percentile(P[st, 0], 99))
    stove_c = np.array([xs_far - 0.5 * stove_square_m, 0.5 * (ys[0] + ys[1])])
    stove_top = float(np.percentile(H[st & (np.abs(P[:, 0] - stove_c[0]) < 0.08)], 90))

    # --- knob: the dark lever 3.7-7 cm tall in front of the square
    kn = bench & (H > 0.037) & (H < 0.075) & (np.abs(P[:, 1] - stove_c[1]) < 0.08) & \
        (P[:, 0] < stove_c[0] - 0.5 * stove_square_m + 0.01) & (P[:, 0] > stove_c[0] - 0.25)
    if kn.sum() < 100:
        raise RuntimeError(f"stove knob not found: {int(kn.sum())} px in the 37-75 mm band before the stove")
    knob_meas = np.array([np.median(P[kn, 0]), 0.5 * sum(np.percentile(P[kn, 1], [2, 98]))])
    knob_top = float(np.percentile(H[kn], 98))
    # lever heading: principal axis of the lever's footprint (it is ~4x longer than thick)
    kxy = P[kn, :2] - P[kn, :2].mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(kxy.T))
    major = evecs[:, 1]
    lever_yaw = float(np.degrees(np.arctan2(major[1], major[0])))
    lever_yaw = (lever_yaw + 90.0) % 180.0 - 90.0
    knob_model = stove_c - np.array([knob_offset_m, 0.0])

    ev = (f"pot lid at ({pot_xy[0]:.3f},{pot_xy[1]:.3f}) top {pot_top*1000:.0f} mm; stove square centre "
          f"({stove_c[0]:.3f},{stove_c[1]:.3f}) y-width {(ys[1]-ys[0])*1000:.0f} mm; knob lever median "
          f"({knob_meas[0]:.3f},{knob_meas[1]:.3f}) vs square-offset ({knob_model[0]:.3f},{knob_model[1]:.3f}); "
          f"lever heading {lever_yaw:.1f} deg")
    log.info("scene", extra={"data": {"evidence": ev}})
    return {
        "route": "found",
        "lever_yaw_deg": lever_yaw,
        "pot_center": _v3([pot_xy[0], pot_xy[1], table_z]),
        "pot_top_z": table_z + pot_top,
        "pot_y_extent": [float(pot_y_ext[0]), float(pot_y_ext[1])],
        "stove_center": _v3([stove_c[0], stove_c[1], table_z]),
        "stove_top_z": table_z + stove_top,
        "knob_center": _v3([knob_model[0], knob_meas[1], table_z]),
        "knob_top_z": table_z + knob_top,
        "burner_center": _v3([stove_c[0], stove_c[1], table_z + stove_top]),
        "table_z": table_z,
        "evidence": ev,
    }
