"""Pick out one ranked cube in a fresh head-camera look, by its measured size, not by re-ranking.

A placed cube can hide a smaller waiting one from the head camera, so the
blobs seen now are matched to the plan's measured side (within 4 mm; the size
classes are at least 6 mm apart) and the one nearest the cube's start is taken
(a missed grasp may have pushed it). When no blob matches - hidden, or
merged with a neighbour - the cube has not been touched yet, so its start
position and size from the first look are used; the close wrist-camera look
from the hover re-measures it anyway.
"""

import json
import logging
import math
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    cube: dict
    from_memory: bool
    evidence: str


def run(ctx: NodeContext, rank: str, plan: str, blobs: list) -> Output:
    plan = json.loads(plan) if isinstance(plan, str) else plan
    side = plan["sides"][rank]
    start = plan["start"][rank]
    cands = [(math.hypot(b["center"]["x"] - start["x"], b["center"]["y"] - start["y"]), b)
             for b in blobs if abs(b["side"] - side) < 0.004]
    if cands:
        cube = dict(min(cands, key=lambda c: c[0])[1])
        memory = False
    else:
        cube = dict(plan["cubes"][rank])
        memory = True
    cube["rank"] = rank
    ev = (f"{rank} cube ({side * 1000:.1f} mm) at ({cube['center']['x']:.3f}, {cube['center']['y']:.3f})"
          + (" from the first look (not visible now)" if memory else ""))
    log.info("locate", extra={"data": {"cube": cube, "from_memory": memory}})
    return {"route": "found", "cube": cube, "from_memory": memory, "evidence": ev}
