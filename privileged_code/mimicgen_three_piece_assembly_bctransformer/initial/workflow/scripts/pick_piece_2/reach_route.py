"""Top-level reach router: is this part beyond the radius where a top-down
grasp + lift is reliable on this arm?  (Measured on the first full sweep:
piece_1 at radius >= 0.75 m succeeded 7/31, 0.70-0.75 m 24/27.)"""
import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    radius_m: float


def run(ctx: NodeContext, object_name: str, far_radius_m: float, target_name: str = "",
        target_below_r: float = 9.0) -> Output:
    p = ctx.tool("sim.get_object_pose", object_name=object_name)["pose"]["position"]
    r = math.hypot(float(p["x"]), float(p["y"]))
    rt = 0.0
    if target_name:
        t = ctx.tool("sim.get_object_pose", object_name=target_name)["pose"]["position"]
        rt = math.hypot(float(t["x"]), float(t["y"]))
    # a far part is picked directly with an outward-tilted wrist unless its
    # target is near the column: carrying that tilt inward runs the wrist into
    # its stops (dev seeds 8200045/052), so it is relocated first instead
    route = "far" if (r > far_radius_m and (not target_name or rt < target_below_r)) else "near"
    logger.info("reach_route", extra={"data": {"object": object_name, "r": r, "target_r": rt, "route": route}})
    return {"route": route, "radius_m": r}
