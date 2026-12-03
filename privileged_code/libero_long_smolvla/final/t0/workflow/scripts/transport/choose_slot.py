"""Choose where in the basket the second can goes, given where the first one is.

Searches the basket floor for the can centre that keeps the most room - the
smaller of its clearance to the inner walls and its clearance to the can
already standing there (both measured, the latter by ``locate_placed_can``).
Falls back to ``default_dx``/``default_dy`` when the first can was not seen.
Returns the slot as an offset from the perceived basket centre.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    slot_dx: float
    slot_dy: float
    clearance_m: float


def run(
    ctx: NodeContext,
    container_obb: dict,
    occupied_xy: dict,
    occupied_found: bool,
    default_dx: float = -0.0255,
    default_dy: float = -0.019,
    can_radius: float = 0.031,
    floor_x: tuple = (-0.061, 0.066),
    floor_y: tuple = (-0.059, 0.060),
    max_abs_dx: float = 0.02,
) -> Output:
    c = container_obb["center"]
    cx, cy = float(c["x"]), float(c["y"])
    if not occupied_found:
        return {"slot_dx": default_dx, "slot_dy": default_dy, "clearance_m": -1.0}
    ox, oy = float(occupied_xy["x"]) - cx, float(occupied_xy["y"]) - cy
    # The jaws close across x inside the basket: past |dx| = max_abs_dx a finger meets an end wall.
    xs = np.linspace(max(floor_x[0] + can_radius, -max_abs_dx), min(floor_x[1] - can_radius, max_abs_dx), 41)
    ys = np.linspace(floor_y[0] + can_radius, floor_y[1] - can_radius, 41)
    gx, gy = np.meshgrid(xs, ys)
    wall = np.minimum.reduce([gx - (floor_x[0] + can_radius), (floor_x[1] - can_radius) - gx,
                              gy - ys[0], ys[-1] - gy])
    other = np.hypot(gx - ox, gy - oy) - 2 * can_radius
    score = np.minimum(wall, other)
    i = np.unravel_index(int(np.argmax(score)), score.shape)
    dx, dy, clear = float(gx[i]), float(gy[i]), float(score[i])
    logger.info("slot", extra={"data": {"occupied_offset": [ox, oy], "slot": [dx, dy], "clearance_m": clear}})
    return {"slot_dx": dx, "slot_dy": dy, "clearance_m": clear}
