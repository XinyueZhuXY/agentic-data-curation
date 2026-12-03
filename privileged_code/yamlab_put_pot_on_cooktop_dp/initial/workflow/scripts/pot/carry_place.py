"""Lift the pot with both hands, carry it level to above the cooktop, lower it onto the cooktop."""
import logging
import os
import sys
from typing import TypedDict

import numpy as np
from gap import NodeContext

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import potlib as pl  # noqa: E402

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    left_opening: float
    right_opening: float
    evidence: str


def run(ctx: NodeContext, left: dict, right: dict, lift_speed: float = 0.05, carry_speed: float = 0.08,
        lower_speed: float = 0.03, hold_after_lift: int = 12, min_opening: float = 0.02) -> Output:
    L, Rr = left["poses"], right["poses"]
    ctx.tool("robot.move_linear_both", left_pose=L["lift"], right_pose=Rr["lift"], speed_mps=float(lift_speed))
    ctx.tool("robot.wait_steps", frames=int(hold_after_lift))
    obs = ctx.tool("robot.get_observation")
    lo = float(obs["arms"][0]["finger_opening"]); ro = float(obs["arms"][1]["finger_opening"])
    if lo <= min_opening or ro <= min_opening:
        raise RuntimeError(f"lost the pot on lift: finger openings L {lo:.3f} R {ro:.3f}")
    ctx.tool("robot.move_linear_both", left_pose=L["carry"], right_pose=Rr["carry"], speed_mps=float(carry_speed))
    ctx.tool("robot.move_linear_both", left_pose=L["place"], right_pose=Rr["place"], speed_mps=float(lower_speed))
    ctx.tool("robot.wait_steps", frames=6)
    obs = ctx.tool("robot.get_observation")
    lo2 = float(obs["arms"][0]["finger_opening"]); ro2 = float(obs["arms"][1]["finger_opening"])
    ev = f"after lift openings L {lo:.3f} R {ro:.3f}; at place L {lo2:.3f} R {ro2:.3f}"
    log.info("carry", extra={"data": {"evidence": ev}})
    return {"route": "placed", "left_opening": lo2, "right_opening": ro2, "evidence": ev}
