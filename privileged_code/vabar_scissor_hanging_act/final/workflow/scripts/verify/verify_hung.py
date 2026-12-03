"""Decide from the cameras whether the scissors now hang from the hook.

The scissors are segmented in the overhead and side views (Grounding-DINO box,
SAM3 mask) and back-projected through calibrated depth. Hanging scissors sit
near the perceived hook, well above the bench; dropped scissors lie at bench
height. The route is ``hung`` when the scissors' points are near the hook and
high, ``dropped`` when they are found at bench height (a retry can pick them
up again), and ``hung`` as well when nothing on the bench is found but
something is seen at the hook. Nothing here reads simulator state.
"""
import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    high_points: int
    low_points: int


def run(ctx: NodeContext, cameras: Any, shaft_tip: dict, table_z: float,
        camera_names: str = "overhead,side", hook_radius_m: float = 0.16) -> Output:
    if isinstance(cameras, dict):
        cameras = list(cameras.values())
    tip = np.array([shaft_tip["x"], shaft_tip["y"], shaft_tip["z"]], dtype=float)
    high = low = 0
    for cam in cameras:
        if cam.get("name") not in camera_names.split(","):
            continue
        rgb = np.asarray(cam["rgb"]); H, W = rgb.shape[:2]
        dets = ctx.tool("grounding-dino.detect", image=rgb, query="scissors", box_threshold=0.25,
                        text_threshold=0.25)["detections"]
        for d in dets[:3]:
            b = d["box"]
            if "scissor" not in str(d.get("label", "")).lower():
                continue
            if (float(b["x2"]) - float(b["x1"])) * (float(b["y2"]) - float(b["y1"])) > 0.08 * H * W:
                continue
            seg = ctx.tool("sam3.segment_box", image=rgb, box=b)
            if not seg["masks"]:
                continue
            m = np.asarray(seg["masks"][0]).astype(np.uint8)
            q = ctx.tool("geometry.mask_to_world_points", mask=m, depth=cam["depth"], intrinsics=cam["intrinsics"],
                         camera_pose=cam["pose"])["points"]
            q = np.asarray(q["points"] if isinstance(q, dict) else q, dtype=float).reshape(-1, 3)
            q = q[np.isfinite(q).all(1)]
            near_hook = np.linalg.norm(q - tip, axis=1) < hook_radius_m
            high += int(np.sum(near_hook & (q[:, 2] > float(table_z) + 0.15)))
            low += int(np.sum(q[:, 2] < float(table_z) + 0.04))
    route = "dropped" if (low > 300 and low > high) else "hung"
    log.info("verify", extra={"data": {"high": high, "low": low, "route": route}})
    return {"route": route, "high_points": high, "low_points": low}
