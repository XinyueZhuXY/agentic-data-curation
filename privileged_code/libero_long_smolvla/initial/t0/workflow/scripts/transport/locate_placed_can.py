"""Look into the basket from the wrist camera and find the can just released.

``perceiving-objects-by-height`` applied to the hand camera after the release
retract: the hand stands at the carry height straight above the basket, so
the camera looks down into it. Depth pixels inside the basket's inner
footprint whose height lies in the band of a can top resting on the basket
floor (above the floor, below the rim) are candidates; the can's lid is the
one flat disc among them - the sharpest height peak, grouped into connected
blobs, the largest lid-sized blob - and its centroid is the can's axis. The
liner folds that share the band are sloped, so they do not survive the
peak; the rim stands above the band and the open fingers far above it.

Returns ``found`` and the can's ``placed_xy`` (or the basket centre with
``found`` False when nothing is in the band - the can did not land inside).
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.ndimage import binary_opening, label
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


class Output(TypedDict):
    found: bool
    placed_xy: dict
    n_points: int
    top_z: float


def _world_points(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(frame["depth"], dtype=np.float64)
    k = np.asarray(frame["intrinsics"], dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0.0)
    cam = np.stack([(us - k[0, 2]) * z / k[0, 0], (vs - k[1, 2]) * z / k[1, 1], z], axis=-1)
    rot, pos = frame["pose"]["rotation"], frame["pose"]["position"]
    r = Rotation.from_quat([rot["x"], rot["y"], rot["z"], rot["w"]]).as_matrix()
    return cam @ r.T + np.array([pos["x"], pos["y"], pos["z"]]), valid


def run(
    ctx: NodeContext,
    cameras: list,
    container_obb: dict,
    table_z: float,
    camera_name: str = "robot0_eye_in_hand",
    inner_half_x: float = 0.058,
    inner_half_y: float = 0.055,
    band: tuple = (0.075, 0.135),
    min_points: int = 150,
    lid_max_m: float = 0.075,
) -> Output:
    cams = list(cameras.values()) if isinstance(cameras, dict) else list(cameras or [])
    cam = next((c for c in cams if c.get("name") == camera_name), None)
    c = container_obb["center"]
    cx, cy = float(c["x"]), float(c["y"])
    if cam is None:
        return _none(cx, cy, 0, f"no camera frame named {camera_name!r}")
    world, valid = _world_points(cam)
    h = world[..., 2] - float(table_z)
    m = valid & (np.abs(world[..., 0] - cx) < inner_half_x) & (np.abs(world[..., 1] - cy) < inner_half_y) \
        & (h > band[0]) & (h < band[1])
    n = int(m.sum())
    if n < min_points:
        return _none(cx, cy, n, "nothing in the can-top band")
    hist, edges = np.histogram(h[m], bins=np.arange(band[0], band[1] + 0.002, 0.002))
    peak = float(edges[int(np.argmax(hist))]) + 0.001
    disc = binary_opening(m & (np.abs(h - peak) < 0.003), iterations=2)
    labels, n_lab = label(disc)
    best = None
    for lab in range(1, n_lab + 1):
        blob = labels == lab
        pts = world[blob][:, :2]
        if len(pts) < min_points:
            continue
        span = pts.max(axis=0) - pts.min(axis=0)
        if not (0.035 <= span.min() and span.max() <= lid_max_m):
            continue
        if best is None or len(pts) > len(best):
            best = pts
    if best is None:
        return _none(cx, cy, n, f"no lid-sized flat blob at {peak * 1000:.0f} mm")
    xy = best.mean(axis=0)
    logger.info("placed can", extra={"data": {"xy": xy.tolist(), "offset": [xy[0] - cx, xy[1] - cy],
                                              "top_h": peak, "n_points": int(len(best))}})
    return {"found": True, "placed_xy": {"x": float(xy[0]), "y": float(xy[1])}, "n_points": int(len(best)),
            "top_z": peak}


def _none(cx: float, cy: float, n: int, why: str) -> Output:
    logger.info("no can top in the basket", extra={"data": {"n_points": n, "why": why}})
    return {"found": False, "placed_xy": {"x": cx, "y": cy}, "n_points": n, "top_z": 0.0}
