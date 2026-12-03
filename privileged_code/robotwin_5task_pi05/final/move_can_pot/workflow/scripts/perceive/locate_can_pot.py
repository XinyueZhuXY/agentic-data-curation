"""Locate the sauce can and the pot from the head camera's metric depth.

No detector and no privileged state: every head-camera depth pixel is lifted
into the world frame with the camera's own intrinsics and camera-to-world pose,
and objects are what stands above the table top (z = 0.74 m). The pot is the
blob around the table centre; the can is the blob beside it (the reset keeps
the can >= 0.3 m from the pot centre). The can's axis is the centroid of its
top cap (the highest points of its blob, see `_cap`) and its height is the cap's height
above the table. The head camera finds both objects, but a can at |x| ~ 0.3
sits at the edge of its view and the cut-off cap pulls the centroid inward
(~2 cm); the wrist camera of the can's side looks straight at it from the
reset pose, so the can is re-measured there (head-camera estimate as the
fallback when the wrist view sees too little of it).
"""

from __future__ import annotations

import logging
from typing import TypedDict

import numpy as np

from gap import NodeContext

logger = logging.getLogger(__name__)

TABLE_Z = 0.74


class Output(TypedDict):
    exit: str
    can_center: dict
    can_height_m: float
    can_radius_m: float
    pot_center: dict
    pot_half_x_m: float
    arm_id: int
    n_can_points: int
    can_source: str
    head_can_xy: list


def _world_points(cam: dict) -> np.ndarray:
    depth = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    t = np.asarray(cam["pose_mat"], dtype=np.float64)
    v, u = np.nonzero(depth > 0)
    d = depth[v, u]
    x = (u - k[0, 2]) * d / k[0, 0]
    y = (v - k[1, 2]) * d / k[1, 1]
    pc = np.stack([x, y, d], axis=1)
    return pc @ t[:3, :3].T + t[:3, 3]


def _above(pts: np.ndarray, min_above_m: float) -> np.ndarray:
    return pts[(pts[:, 2] > TABLE_Z + min_above_m) & (pts[:, 2] < TABLE_Z + 0.30)
                & (np.abs(pts[:, 0]) < 0.45) & (pts[:, 1] > -0.12) & (pts[:, 1] < 0.35)]


def _cap(can: np.ndarray, band_m: float = 0.004) -> tuple:
    """Centre of the top cap: midpoint of its 2-98 % extent in x and y.

    The extent, not the centroid: from an oblique view the top few mm of the
    cap's near-side wall fall in the band too and pull a centroid ~7 mm toward
    the camera, while they barely move the cap's extent.
    """
    zmax = float(can[:, 2].max())
    cap = can[can[:, 2] > zmax - band_m]
    lo, hi = np.percentile(cap[:, :2], 2, axis=0), np.percentile(cap[:, :2], 98, axis=0)
    cxy = (lo + hi) / 2
    radius = float((hi[0] - lo[0]) / 2)
    return cxy, zmax, radius, len(cap)


def run(ctx: NodeContext, camera: str = "head_camera", min_above_m: float = 0.012,
        min_cap_points: int = 20) -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = {c["name"]: c for c in obs["cameras"]}
    above = _above(_world_points(cams[camera]), min_above_m)
    r = np.hypot(above[:, 0], above[:, 1])
    pot = above[r < 0.17]
    if len(pot) < 50:
        raise RuntimeError(f"pot not seen: {len(pot)} points above the table near the centre")
    pot_xy = [float((pot[:, 0].min() + pot[:, 0].max()) / 2), float((pot[:, 1].min() + pot[:, 1].max()) / 2)]
    pot_half_x = float((pot[:, 0].max() - pot[:, 0].min()) / 2)

    can = above[(np.abs(above[:, 0]) > 0.15) & (r > 0.2)]
    if len(can) < 30:
        raise RuntimeError(f"can not seen: {len(can)} points beside the pot")
    side = np.sign(np.median(can[:, 0]))
    can = can[np.sign(can[:, 0]) == side]
    # keep the blob around the median column (drops stray pixels)
    med = np.median(can[:, :2], axis=0)
    can = can[np.hypot(can[:, 0] - med[0], can[:, 1] - med[1]) < 0.08]
    cxy, zmax, radius, n_cap = _cap(can)
    head_xy = [float(cxy[0]), float(cxy[1])]
    source = camera
    wrist = cams.get("left_camera" if side < 0 else "right_camera")
    if wrist is not None:
        wp = _above(_world_points(wrist), min_above_m)
        wp = wp[np.hypot(wp[:, 0] - cxy[0], wp[:, 1] - cxy[1]) < 0.07]
        if len(wp) >= 3 * min_cap_points:
            wxy, wz, wr, wn = _cap(wp)
            if wn >= min_cap_points:
                cxy, zmax, radius, n_cap, source = wxy, wz, wr, wn, wrist["name"]
    out: Output = {
        "exit": "found",
        "can_center": {"x": float(cxy[0]), "y": float(cxy[1]), "z": TABLE_Z},
        "can_height_m": zmax - TABLE_Z,
        "can_radius_m": radius,
        "pot_center": {"x": pot_xy[0], "y": pot_xy[1], "z": TABLE_Z},
        "pot_half_x_m": pot_half_x,
        "arm_id": 0 if cxy[0] < 0 else 1,
        "n_can_points": int(len(can)),
        "can_source": source,
        "head_can_xy": head_xy,
    }
    logger.info("located", extra={"data": out})
    return out
