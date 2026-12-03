"""Report the held part's xy error to the target body's root (diagnostic)."""
import logging
import math
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    xy_error_m: float
    route: str


def run(ctx: NodeContext, held_name: str, target_name: str, max_error_m: float = 0.0,
        max_dx_m: float = 0.0, max_dy_m: float = 0.0,
        raise_on_fail: bool = True) -> Output:
    h = ctx.tool("sim.get_object_pose", object_name=held_name)["pose"]["position"]
    t = ctx.tool("sim.get_object_pose", object_name=target_name)["pose"]["position"]
    e = math.hypot(float(h["x"]) - float(t["x"]), float(h["y"]) - float(t["y"]))
    logger.info("xy_error", extra={"data": {"err_m": e, "dx": h["x"] - t["x"], "dy": h["y"] - t["y"]}})
    dx, dy = abs(float(h["x"]) - float(t["x"])), abs(float(h["y"]) - float(t["y"]))
    if max_dx_m > 0 and max_dy_m > 0:
        # anisotropic gate: piece_2's slot is open along world x (3 mm clearance across it, in y)
        if (dx > max_dx_m or dy > max_dy_m) and not raise_on_fail:
            return {"xy_error_m": float(e), "route": "more"}
        if dx > max_dx_m or dy > max_dy_m:
            raise RuntimeError(f"held xy error dx={dx*1000:.1f} dy={dy*1000:.1f} mm exceeds gate before descent")
    elif max_error_m > 0 and e > max_error_m and not raise_on_fail:
        return {"xy_error_m": float(e), "route": "more"}
    elif max_error_m > 0 and e > max_error_m:
        raise RuntimeError(f"held xy error {e*1000:.1f} mm > {max_error_m*1000:.1f} mm before descent")
    return {"xy_error_m": float(e), "route": "ok"}
