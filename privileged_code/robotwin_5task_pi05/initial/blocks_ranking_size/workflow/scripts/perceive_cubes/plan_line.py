"""Choose the goal row for the three ranked cubes (largest left, smallest right) and who carries each.

Only the cubes' relative placement matters, so the row may sit anywhere. It runs
along x at a y in front of every cube's starting footprint (no cube is placed
onto, or knocked by, a cube still waiting to move, and the placed row does not
hide the waiting cubes from the head camera). Each arm sets cubes down
accurately only on its own side and a little past the middle (measured: the
right arm reaching low to x < -0.07 lands centimetres short), so the row centre and the gap
between faces are searched for an assignment in which every cube can be picked
by an arm that can also set it down in its slot (measured: the left arm sets
down accurately out to x = +0.096, the right arm only to about x = 0; the
right arm sent low to x = -0.077 or -0.094 stopped 2.5-5 cm short). Ties prefer a centred row, the
widest gap, and the arm on the cube's own side.
"""

import json
import logging
import math
from itertools import product
from typing import TypedDict

import numpy as np
from gap import NodeContext

log = logging.getLogger(__name__)

TABLE_Z = 0.74
RANKS = ("large", "medium", "small")


class Output(TypedDict):
    plan: dict
    plan_json: str
    evidence: str


def _arms_for(start_x: float, goal_x: float, pick_reach: float, left_place_max: float,
              right_place_min: float) -> list[int]:
    arms = []
    if start_x <= pick_reach and goal_x <= left_place_max:
        arms.append(0)
    if start_x >= -pick_reach and goal_x >= right_place_min:
        arms.append(1)
    return arms


def run(ctx: NodeContext, cubes: list, row_y_max: float = -0.18, row_y_min: float = -0.20,
        clearance_m: float = 0.04, gaps_m: list | None = None, pick_reach_m: float = 0.12,
        left_place_max_x: float = 0.10, right_place_min_x: float = -0.06) -> Output:
    gaps_m = gaps_m or [0.035, 0.028, 0.021, 0.015, 0.010]
    by_rank = {c["rank"]: c for c in cubes}
    sides = {r: float(by_rank[r]["side"]) for r in RANKS}
    starts = {r: by_rank[r]["center"] for r in RANKS}
    front = min(c["center"]["y"] - c["side"] / 2 * math.sqrt(2) for c in cubes)
    row_y = max(min(row_y_max, front - clearance_m - sides["large"] / 2), row_y_min)

    best = None
    for gap in gaps_m:
        d_lm = sides["large"] / 2 + sides["medium"] / 2 + gap
        d_ms = sides["medium"] / 2 + sides["small"] / 2 + gap
        for xm in sorted(np.arange(-0.10, 0.1001, 0.005), key=abs):
            gx = {"large": xm - d_lm, "medium": xm, "small": xm + d_ms}
            options = [_arms_for(starts[r]["x"], gx[r], pick_reach_m, left_place_max_x, right_place_min_x)
                       for r in RANKS]
            if not all(options):
                continue
            arms = {}
            for r, opts in zip(RANKS, options):
                own = 0 if (starts[r]["x"] + gx[r]) / 2 < 0 else 1
                arms[r] = own if own in opts else opts[0]
            best = (gap, float(xm), gx, arms)
            break
        if best:
            break
    feasible = best is not None
    if not feasible:  # cannot happen with the gaps above; keep a centred row and the side rule
        gap = gaps_m[-1]
        d_lm = sides["large"] / 2 + sides["medium"] / 2 + gap
        d_ms = sides["medium"] / 2 + sides["small"] / 2 + gap
        gx = {"large": -d_lm, "medium": 0.0, "small": d_ms}
        arms = {r: 0 if (starts[r]["x"] + gx[r]) / 2 < 0 else 1 for r in RANKS}
        best = (gap, 0.0, gx, arms)
    gap, xm, gx, arms = best
    goals = {r: {"x": float(gx[r]), "y": float(row_y)} for r in RANKS}
    plan = {"row_y": row_y, "row_centre_x": xm, "gap_m": gap, "feasible": feasible, "goals": goals,
            "arms": arms, "sides": sides, "start": starts,
            "cubes": {r: by_rank[r] for r in RANKS}}
    ev = (f"row y={row_y:.3f} centre x={xm:.3f} gap={gap * 1000:.0f} mm; "
          + ", ".join(f"{r} by {'left' if arms[r] == 0 else 'right'} -> ({goals[r]['x']:.3f}, {goals[r]['y']:.3f})"
                      for r in RANKS))
    log.info("plan", extra={"data": plan})
    return {"plan": plan, "plan_json": json.dumps(plan), "evidence": ev}
