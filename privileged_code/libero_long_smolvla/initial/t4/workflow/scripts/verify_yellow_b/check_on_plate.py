"""Judge from a fresh scene-camera look whether the mug now stands upright on the plate.

On the plate: the re-found rim circle's centre is within ``tol_m`` of the plate centre (the
plate perceived before anything was put on it - a mug standing on it hides most of its rim)
and the rim stands at least ``min_rim_above_floor_m`` above the plate floor (upright, not
lying on its side). Routes ``on_plate`` / ``off_plate``.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from gap_core.types import OrientedBoundingBox

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    offset_m: float
    evidence: str


def run(
    ctx: NodeContext,
    mug_obb: OrientedBoundingBox,
    plate_obb: OrientedBoundingBox,
    tol_m: float = 0.035,
    min_rim_above_floor_m: float = 0.08,
) -> Output:
    m, p = mug_obb["center"], plate_obb["center"]
    off = float(np.hypot(float(m["x"]) - float(p["x"]), float(m["y"]) - float(p["y"])))
    rim = float(m["z"]) + float(mug_obb["extent"]["z"])
    floor = float(p["z"]) - float(plate_obb["extent"]["z"])
    ok = off <= tol_m and rim - floor >= min_rim_above_floor_m
    route = "on_plate" if ok else "off_plate"
    log.info("on_plate", extra={"data": {"offset_m": off, "rim_above_floor": rim - floor, "route": route}})
    return {"route": route, "offset_m": off,
            "evidence": f"cup centre {off * 100:.1f} cm from the plate centre, rim {(rim - floor) * 100:.1f} cm above its floor"}
