"""Button point of a top-pressed control from its depth blob.

The bell's button is the highest part of the blob, on the bell's vertical
axis. Its xy is the centroid of the points within ``top_band_m`` of the blob's
top; its z is the blob's top. The arm on the bell's side (x < 0 -> left) is
chosen, and the engagement (hover) end pose straight above the button with the
fingers pointing down is returned.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)

# end-pose rotation whose +x (out through the fingers) points straight down
TOP_DOWN = {"w": 0.5, "x": -0.5, "y": 0.5, "z": 0.5}
TCP_OFFSET_M = 0.12


class Output(TypedDict):
    route: str
    button: dict
    arm_id: int
    engagement_pose: dict
    evidence: str


def run(
    ctx: NodeContext,
    cloud: Any,
    top_band_m: float = 0.012,
    hover_m: float = 0.08,
    table_z: float = 0.74,
) -> Output:
    pts = np.asarray((cloud or {}).get("points", []), dtype=np.float64).reshape(-1, 3)
    if len(pts) < 20:
        return {"route": "not_found", "button": {}, "arm_id": -1, "engagement_pose": {},
                "evidence": f"only {len(pts)} points in the blob"}
    top = float(np.percentile(pts[:, 2], 98))
    sel = pts[pts[:, 2] >= top - float(top_band_m)]
    xy = np.median(sel[:, :2], axis=0)
    button = {"x": float(xy[0]), "y": float(xy[1]), "z": top}
    arm_id = 0 if button["x"] < 0 else 1
    tcp_z = top + float(hover_m)
    engagement = {"position": {"x": button["x"], "y": button["y"], "z": tcp_z + TCP_OFFSET_M},
                  "rotation": dict(TOP_DOWN)}
    ev = (f"button ({button['x']:.4f}, {button['y']:.4f}, {top:.4f}) from {len(sel)}/{len(pts)} top points; "
          f"blob xy extent {np.ptp(pts[:, 0]):.3f} x {np.ptp(pts[:, 1]):.3f}, height {top - table_z:.3f}; arm {arm_id}")
    logger.info("button", extra={"data": {"button": button, "arm_id": arm_id, "n_top": int(len(sel)),
                                          "n_points": int(len(pts)), "height": top - table_z}})
    return {"route": "found", "button": button, "arm_id": arm_id, "engagement_pose": engagement,
            "evidence": ev}
