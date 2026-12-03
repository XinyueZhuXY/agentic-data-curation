"""Did the lift take the cube? Compare a fresh head-camera look with where it was picked.

After the lift the cube must have left the table: no blob of its size class
(within 4 mm of its measured side; the three classes are at least 6 mm apart)
may remain anywhere on the table - a cube pushed aside by a missed grasp has
moved but is not held. Routes `held` or `missed`.
"""

import logging
import math
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    evidence: str


def run(ctx: NodeContext, grasp: dict, blobs: list) -> Output:
    cube = grasp["cube"]
    c = cube["center"]
    left = [b for b in blobs if abs(b["side"] - cube["side"]) < 0.004]
    route = "missed" if left else "held"
    ev = (f"{cube['rank']} cube still on the table at ({left[0]['center']['x']:.3f}, {left[0]['center']['y']:.3f})"
          if left else f"{cube['rank']} cube gone from the table (picked at ({c['x']:.3f}, {c['y']:.3f}))")
    log.info("check_held", extra={"data": {"route": route, "evidence": ev}})
    return {"route": route, "evidence": ev}
