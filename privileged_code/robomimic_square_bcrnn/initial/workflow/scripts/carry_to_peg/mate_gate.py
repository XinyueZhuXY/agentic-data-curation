"""Route on the residual of placing-held-feature's mate composition.

`distance_m` is the number placing-held-feature says to watch shrink: below
`tol_m` the held feature is on the target and the leg is done; otherwise the
hand goal is executed and the composition re-run from live poses.
"""

import logging
from typing import Any, TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    distance_m: float


def run(ctx: NodeContext, distance_m: float, move_m: Any = None, tol_m: float = 0.002,
        xy_tol_m: float = 0.0) -> Output:
    d = float(distance_m)
    if d < 0.0:
        route = "unknown"
    else:
        xy = d
        if xy_tol_m > 0.0 and isinstance(move_m, dict) and "x" in move_m:
            xy = (float(move_m["x"]) ** 2 + float(move_m["y"]) ** 2) ** 0.5
            route = "aligned" if (xy < xy_tol_m and d < tol_m) else "move"
        else:
            route = "aligned" if d < tol_m else "move"
    log.info("mate_gate", extra={"data": {"distance_m": d, "move_m": move_m, "route": route}})
    return {"route": route, "distance_m": d}
