"""Look at the table where the peg was set down: is it standing on one end?

Depth only: pixels 0.15-0.30 m above the fitted table near the place point.
A standing 0.24 m peg shows a top close to its length above the table and a
small footprint; a peg that fell shows nothing that tall.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    top_m: float
    n_points: int
    evidence: str


def run(
    ctx: NodeContext,
    observation: dict[str, Any],
    plane_point: Any,
    plane_normal: Any,
    near: dict[str, float] | None = None,
    camera_name: str = "base_camera",
    radius_m: float = 0.06,
    expect_top_m: float = 0.24,
    tol_m: float = 0.025,
) -> Output:
    cams = observation.get("cameras") or []
    cam = next(c for c in cams if c.get("name") == camera_name)
    depth = np.asarray(cam["depth"], dtype=float)
    k = np.asarray(cam["intrinsics"], dtype=float)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    pc = np.stack([(us - k[0, 2]) * depth / k[0, 0], (vs - k[1, 2]) * depth / k[1, 1], depth], -1)
    r, t = cam["pose"]["rotation"], cam["pose"]["position"]
    R = Rotation.from_quat([r["x"], r["y"], r["z"], r["w"]]).as_matrix()
    world = pc @ R.T + np.array([t["x"], t["y"], t["z"]])
    p0 = np.array([plane_point[k_] for k_ in "xyz"]) if isinstance(plane_point, dict) else np.asarray(plane_point)
    n = np.array([plane_normal[k_] for k_ in "xyz"]) if isinstance(plane_normal, dict) else np.asarray(plane_normal)
    hgt = (world - p0) @ n
    if near is None:                                    # the hand opened right above where it stood the peg
        near = observation["arms"][0]["ee_pose"]["position"]
    q = np.array([near["x"], near["y"]])
    d = np.linalg.norm(world[..., :2] - q, axis=-1)
    sel = valid & (d < radius_m) & (hgt > 0.15) & (hgt < 0.32)
    npts = int(sel.sum())
    top = float(np.percentile(hgt[sel], 98)) if npts > 20 else 0.0
    ok = abs(top - expect_top_m) <= tol_m
    ev = f"{npts} px 0.15-0.32 m up within {radius_m * 100:.0f} cm of the place point, top {top * 1000:.0f} mm"
    log.info("verify", extra={"data": {"top_m": top, "n": npts}})
    return {"route": "standing" if ok else "not_standing", "top_m": top, "n_points": npts, "evidence": ev}
