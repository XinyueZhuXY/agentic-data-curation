"""Judge from the scene cameras whether the lid is down.

The open lid is a light-gray plate standing up to ~10 cm above the rim
behind the holder; the closed lid lies flat about 2-3 cm above the rim,
covering it. Light-gray points near the holder and above the seated pod's
top are the lid; if their high percentile is low, the lid is down.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    lid_top_above_rim_m: float
    n_lid: int


def _world(cam: dict[str, Any]) -> np.ndarray:
    d = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pc = np.stack([(u - k[0, 2]) * d / k[0, 0], (v - k[1, 2]) * d / k[1, 1], d], axis=-1)
    q, t = cam["pose"]["rotation"], cam["pose"]["position"]
    rm = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    return pc @ rm.T + np.array([t["x"], t["y"], t["z"]])


def run(ctx: NodeContext, holder_center: dict, rim_z: float, closed_below_m: float = 0.05) -> Output:
    obs = ctx.tool("robot.get_observation")
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    c = np.array([float(holder_center["x"]), float(holder_center["y"])])
    pts = []
    for cam in cams:
        if cam.get("name") not in ("agentview", "frontview"):
            continue
        w = _world(cam)
        rgb = np.asarray(cam["rgb"]).astype(np.int32)
        gray = (np.abs(rgb[..., 0] - rgb[..., 1]) < 14) & (np.abs(rgb[..., 1] - rgb[..., 2]) < 14) & (rgb[..., 0] > 95)
        r = np.hypot(w[..., 0] - c[0], w[..., 1] - c[1])
        m = gray & (r < 0.12) & (w[..., 2] > rim_z + 0.014) & (w[..., 2] < rim_z + 0.14)
        pts.append(w[m])
    p = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(p) < 30:
        raise RuntimeError(f"verify_lid: lid not seen ({len(p)} light points near the holder)")
    top = float(np.percentile(p[:, 2], 95)) - float(rim_z)
    closed = top < closed_below_m
    logger.info("verify_lid", extra={"data": {"n_lid": int(len(p)), "lid_p95_above_rim_mm": round(top * 1000, 1),
                                              "closed": closed}})
    return {"route": "closed" if closed else "open", "lid_top_above_rim_m": top, "n_lid": int(len(p))}
