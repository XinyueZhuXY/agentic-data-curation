"""Confirm from the scene cameras that the pod went down into the holder.

After release and retreat the pod's light-gray top should sit just above the
red rim, inside the rim's circle. Pod pixels are the light-gray points within
the holder's radius; if they are found at the seated height the pod is in.
A pod still standing on the rim or tipped reads higher; a pod that missed
leaves no light-gray points inside the circle.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    pod_top_above_rim_m: float
    n_pod: int


def _world(cam: dict[str, Any]) -> np.ndarray:
    d = np.asarray(cam["depth"], dtype=np.float64)
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pc = np.stack([(u - k[0, 2]) * d / k[0, 0], (v - k[1, 2]) * d / k[1, 1], d], axis=-1)
    q, t = cam["pose"]["rotation"], cam["pose"]["position"]
    rm = Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
    return pc @ rm.T + np.array([t["x"], t["y"], t["z"]])


def run(ctx: NodeContext, holder_center: dict, rim_z: float, max_above_m: float = 0.016) -> Output:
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
        gray = (np.abs(rgb[..., 0] - rgb[..., 1]) < 16) & (np.abs(rgb[..., 1] - rgb[..., 2]) < 16) & (rgb[..., 0] > 120)
        r = np.hypot(w[..., 0] - c[0], w[..., 1] - c[1])
        m = gray & (r < 0.024) & (w[..., 2] > rim_z - 0.03) & (w[..., 2] < rim_z + 0.08)
        pts.append(w[m])
    p = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(p) < 20:
        logger.info("verify_insert", extra={"data": {"n_pod": int(len(p))}})
        raise RuntimeError(f"verify_insert: no pod seen inside the holder (only {len(p)} light points within the rim)")
    top = float(np.percentile(p[:, 2], 98)) - float(rim_z)
    ok = -0.004 <= top <= max_above_m
    logger.info("verify_insert", extra={"data": {"n_pod": int(len(p)), "pod_top_above_rim_mm": round(top * 1000, 1), "ok": ok}})
    if not ok:
        raise RuntimeError(f"verify_insert: pod top {top * 1000:.1f} mm above the rim - not seated")
    return {"route": "inserted", "pod_top_above_rim_m": top, "n_pod": int(len(p))}
