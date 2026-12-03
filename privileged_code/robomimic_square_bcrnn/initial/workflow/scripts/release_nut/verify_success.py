"""Route on the environment's own success predicate after release.

`success` only when sim.check_success says so. A nut still around the peg but
above the success height is given time to slide down (`settling`); a nut that
is not around the peg at all is `off_peg`, which the top-level graph re-grasps.
"""

import logging
import math
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    nut_z: float
    xy_err_m: float


def run(ctx: NodeContext, peg_xy: list, on_peg_xy_m: float = 0.03,
        object_name: str = "SquareNut") -> Output:
    ok = bool(ctx.tool("sim.check_success").get("task_completed", False))
    nut = ctx.tool("sim.get_object_pose", object_name=object_name)["pose"]["position"]
    xy = math.hypot(float(nut["x"]) - float(peg_xy[0]), float(nut["y"]) - float(peg_xy[1]))
    z = float(nut["z"])
    if ok:
        route = "success"
    elif xy < on_peg_xy_m:
        route = "settling"
    else:
        route = "off_peg"
    log.info("verify", extra={"data": {"success": ok, "nut_z": z, "xy_err": xy, "route": route}})
    return {"route": route, "nut_z": z, "xy_err_m": xy}
