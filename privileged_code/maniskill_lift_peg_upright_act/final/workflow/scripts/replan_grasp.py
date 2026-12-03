"""Re-centre the grasp over the peg as measured again from the hover pose.

After the hand has reached the hover pose (rotation already turned across the
peg), the peg is measured again from depth. The grasp point is recomputed as
grip_in_m in from the newly measured far end along the newly measured axis;
the hand keeps its current rotation. If the new measurement failed or jumps
implausibly far (> max_shift_m) the first plan is kept.
"""

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    grasp_pose: dict[str, Any]
    align_pose: dict[str, Any]
    far_end: dict[str, float]
    shift_m: float


def run(
    ctx: NodeContext,
    route: str,
    new_far_end: dict[str, float],
    new_axis: dict[str, float],
    old_far_end: dict[str, float],
    old_grasp_pose: dict[str, Any],
    grip_in_m: float,
    hover_m: float = 0.05,
    max_shift_m: float = 0.06,
) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    rot = dict(ee["rotation"])
    old = np.array([old_grasp_pose["position"]["x"], old_grasp_pose["position"]["y"]])
    z = float(old_grasp_pose["position"]["z"])
    far = np.array([old_far_end["x"], old_far_end["y"]])
    g = old
    shift = 0.0
    if route == "found":
        ax = np.array([new_axis["x"], new_axis["y"]])
        ax /= np.linalg.norm(ax)
        nf = np.array([new_far_end["x"], new_far_end["y"]])
        cand = nf - grip_in_m * ax
        shift = float(np.linalg.norm(cand - old))
        if shift <= max_shift_m:
            g, far = cand, nf
    log.info("replan", extra={"data": {"route": route, "shift_mm": shift * 1000, "grasp": g.tolist()}})
    grasp = {"position": {"x": float(g[0]), "y": float(g[1]), "z": z}, "rotation": rot}
    align = {"position": {"x": float(g[0]), "y": float(g[1]), "z": z + hover_m}, "rotation": dict(rot)}
    return {"grasp_pose": grasp, "align_pose": align,
            "far_end": {"x": float(far[0]), "y": float(far[1]), "z": float(old_far_end.get("z", 0.0))},
            "shift_m": shift}
