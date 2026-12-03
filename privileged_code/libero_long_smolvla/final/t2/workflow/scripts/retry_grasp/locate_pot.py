"""Re-find the moka pot on the bench after a grasp attempt came up empty.

Same measurement as the survey's pot branch: in the scene camera, the pixels
standing 7-25 cm above the support plane near the middle of the bench are the
pot (the hand has been parked higher than that), and the highest of them are its
lid knob, on the pot's axis.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    pot_center: dict
    pot_top_z: float


def _world_points(cam: dict):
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


def run(ctx: NodeContext, cameras: Any, table_z: float, camera_name: str = "agentview") -> Output:
    cams = list(cameras.values()) if isinstance(cameras, dict) else list(cameras)
    cam = next(c for c in cams if c.get("name") == camera_name)
    P, valid = _world_points(cam)
    H = P[:, 2] - float(table_z)
    pot = valid & (H > 0.07) & (H < 0.25) & (P[:, 0] > 0.3) & (P[:, 0] < 1.05) & (np.abs(P[:, 1]) < 0.4)
    if pot.sum() < 200:
        raise RuntimeError(f"moka pot not found on re-survey: only {int(pot.sum())} px stand 7-25 cm tall")
    top = float(np.percentile(H[pot], 99.5))
    lid = pot & (H > top - 0.012)
    xy = P[lid, :2].mean(axis=0)
    log.info("pot", extra={"data": {"xy": xy.tolist(), "top": top}})
    return {"pot_center": {"x": float(xy[0]), "y": float(xy[1]), "z": float(table_z)},
            "pot_top_z": float(table_z) + top}
