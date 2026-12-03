"""Carry the held can beside the pot, on its own side, and set it down.

Target: the can's axis at the pot's measured centre y, and `gap_m` beyond the
pot's measured half-width in x (clamped to [min_dx, max_dx] from the pot
centre; the task accepts 0 < |dx| < 0.2). The hand keeps the grasp
orientation, so the can stays where it sits between the jaws: the TCP goes
to the target at carry height, then down to the grasp height plus
`release_clearance_m`, i.e. the can's base just above the table.
"""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)

TCP_OFFSET = 0.12


class Output(TypedDict):
    target_xy: list
    place_ee: dict
    frames: int


def _shift(pose: dict, dx: float, dy: float, dz: float) -> dict:
    p = pose["position"]
    return {"position": {"x": p["x"] + dx, "y": p["y"] + dy, "z": p["z"] + dz},
            "rotation": dict(pose["rotation"])}


def run(ctx: NodeContext, arm_id: int, can_center: dict, pot_center: dict, pot_half_x_m: float,
        grasp: dict, gap_m: float = 0.06, min_dx: float = 0.18, max_dx: float = 0.19,
        carry_lift_m: float = 0.05, release_clearance_m: float = -0.002, settle_frames: int = 5) -> Output:
    side = -1.0 if arm_id == 0 else 1.0
    dx = min(max(pot_half_x_m + gap_m, min_dx), max_dx)
    tx, ty = pot_center["x"] + side * dx, pot_center["y"]
    mx, my = tx - can_center["x"], ty - can_center["y"]
    carry = _shift(grasp, mx, my, carry_lift_m)
    place = _shift(grasp, mx, my, release_clearance_m)
    ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=carry)
    ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=place)
    # v2: set the can down onto the table (2 mm into it; the arm complies) and let it settle before the jaws open,
    # so the release happens from a clear "standing on the table" state (failure analysis: policies opened while
    # the can was still above the table and it tipped over)
    ctx.tool("robot.wait_steps", frames=int(settle_frames))
    frames = int(ctx.tool("robot.get_frame_count")["frames"])
    logger.info("placed", extra={"data": {"target": [tx, ty], "dx": dx, "frames": frames}})
    return {"target_xy": [tx, ty], "place_ee": place, "frames": frames}
