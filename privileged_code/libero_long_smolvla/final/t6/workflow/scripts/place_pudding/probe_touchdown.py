"""DEBUG ONLY (not part of the final graph): carry the held object low over the
table along a list of line segments in small increments, logging the hand
pose with wall-clock stamps, so the evaluator's per-step success flag can be
matched to a location afterwards."""

import logging
import time
from typing import TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    visited: int


def run(ctx: NodeContext, points: list, held_base_z: float, table_z: float,
        hover_m: float = 0.008, step_m: float = 0.01) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    rot = dict(ee["rotation"])
    tcp_to_base = float(ee["position"]["z"]) - float(held_base_z)
    z = float(table_z) + tcp_to_base + hover_m
    n = 0
    for seg in points:
        a, b = np.array(seg[0], float), np.array(seg[1], float)
        cur = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        for zz in (z + 0.05,):
            try:
                ctx.tool("robot.go_to_pose", pose={"position": {"x": cur["x"], "y": cur["y"], "z": zz},
                                                   "rotation": rot}, tolerance=0.01, max_steps=10)
                ctx.tool("robot.go_to_pose", pose={"position": {"x": a[0], "y": a[1], "z": zz},
                                                   "rotation": rot}, tolerance=0.01, max_steps=25)
            except Exception:  # noqa: BLE001
                pass
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
        for i in range(k + 1):
            p = a + (b - a) * i / k
            t0 = time.time()
            try:
                ctx.tool("robot.go_to_pose", pose={"position": {"x": p[0], "y": p[1], "z": z}, "rotation": rot},
                         tolerance=0.003, max_steps=4)
            except Exception:  # noqa: BLE001
                pass
            at = ctx.tool("robot.get_ee_pose")["pose"]["position"]
            log.info("pt", extra={"data": {"i": n, "x": float(p[0]), "y": float(p[1]),
                                           "ee": [at["x"], at["y"], at["z"]], "t0": t0, "t1": time.time()}})
            n += 1
    return {"visited": n}
