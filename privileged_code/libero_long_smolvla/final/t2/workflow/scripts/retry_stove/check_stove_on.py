"""Is the stove on? Read it off the scene camera: a lit burner glows red.

Off, the burner is grey/black (no pixel on the stove top is red); on, its rings
turn bright red (~20 % of the stove-top pixels in the scene camera). The stove
top is the ``roi_half_m`` square around the surveyed burner centre, 0-3.5 cm
above the support plane. Also re-measures the knob lever's heading (principal
axis of the 37-75 mm points within ``lever_r`` of the pivot), so a second
attempt can grip the lever where it now is.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    red_fraction: float
    lever_yaw_deg: float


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


def run(ctx: NodeContext, cameras: Any, burner_center: dict, knob_center: dict, camera_name: str = "agentview",
        roi_half_m: float = 0.07, min_red_fraction: float = 0.05, lever_r: float = 0.06) -> Output:
    cams = list(cameras.values()) if isinstance(cameras, dict) else list(cameras)
    cam = next(c for c in cams if c.get("name") == camera_name)
    P, valid = _world_points(cam)
    rgb = np.asarray(cam["rgb"], dtype=np.float64).reshape(-1, 3)
    table_z = float(knob_center["z"])
    H = P[:, 2] - table_z
    roi = valid & (np.abs(P[:, 0] - burner_center["x"]) < roi_half_m) & \
        (np.abs(P[:, 1] - burner_center["y"]) < roi_half_m) & (H > 0.0) & (H < 0.035)
    red = roi & (rgb[:, 0] > 120) & (rgb[:, 0] > 2.0 * rgb[:, 1]) & (rgb[:, 0] > 2.0 * rgb[:, 2])
    frac = float(red.sum()) / max(1, int(roi.sum()))
    kn = valid & (H > 0.037) & (H < 0.075) & \
        (np.linalg.norm(P[:, :2] - np.array([knob_center["x"], knob_center["y"]]), axis=1) < lever_r)
    yaw = 0.0
    if kn.sum() >= 50:
        kxy = P[kn, :2] - P[kn, :2].mean(axis=0)
        major = np.linalg.eigh(np.cov(kxy.T))[1][:, 1]
        yaw = float((np.degrees(np.arctan2(major[1], major[0])) + 90.0) % 180.0 - 90.0)
    route = "on" if frac >= min_red_fraction else "off"
    log.info("stove", extra={"data": {"red_fraction": frac, "roi_px": int(roi.sum()), "lever_yaw_deg": yaw}})
    return {"route": route, "red_fraction": frac, "lever_yaw_deg": yaw}
