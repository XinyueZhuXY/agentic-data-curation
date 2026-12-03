"""Is the held nut threaded on the peg?

Seated: the nut's centre is below the peg top by `engage_m` and its centre is
within `xy_tol_m` of the peg axis -- the ring is around the peg, not perched on
it. Blocked: the descent stalled on the peg top or slid off to the side; the
caller lifts and re-mates.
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


def run(ctx: NodeContext, peg_xy: list, peg_top_z: float, engage_m: float = 0.03,
        xy_tol_m: float = 0.012, object_name: str = "SquareNut") -> Output:
    nut = ctx.tool("sim.get_object_pose", object_name=object_name)["pose"]["position"]
    xy = math.hypot(float(nut["x"]) - float(peg_xy[0]), float(nut["y"]) - float(peg_xy[1]))
    z = float(nut["z"])
    route = "seated" if (z < float(peg_top_z) - engage_m and xy < xy_tol_m) else "blocked"
    log.info("seated", extra={"data": {"nut_z": z, "xy_err": xy, "route": route}})
    return {"route": route, "nut_z": z, "xy_err_m": xy}
