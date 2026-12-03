"""Is the cube in its slot? A fresh head-camera look must show a blob of its size within 2.5 cm of the goal."""

import json
import logging
import math
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    error_m: float
    evidence: str


def run(ctx: NodeContext, grasp: str, plan: str, blobs: list, tol_m: float = 0.025) -> Output:
    grasp = json.loads(grasp) if isinstance(grasp, str) else grasp
    plan = json.loads(plan) if isinstance(plan, str) else plan
    cube = grasp["cube"]
    goal = plan["goals"][cube["rank"]]
    near = [(math.hypot(b["center"]["x"] - goal["x"], b["center"]["y"] - goal["y"]), b) for b in blobs
            if abs(b["side"] - cube["side"]) < 0.004]
    err = min((d for d, _ in near), default=float("inf"))
    route = "placed" if err < tol_m else "not_placed"
    ev = f"{cube['rank']} cube {err * 1000:.0f} mm from its slot ({goal['x']:.3f}, {goal['y']:.3f})"
    log.info("check_placed", extra={"data": {"route": route, "error_m": err}})
    return {"route": route, "error_m": float(err if math.isfinite(err) else 9.9), "evidence": ev}
