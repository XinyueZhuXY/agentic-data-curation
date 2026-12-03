"""Open both hands, back the fingers out of the handle loops, and hold still while the place latches."""
import logging
import os
import sys
from typing import TypedDict

from gap import NodeContext

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import potlib as pl  # noqa: E402,F401

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    evidence: str


def run(ctx: NodeContext, left: dict, right: dict, open_hold: int = 15, settle: int = 45) -> Output:
    L, Rr = left["poses"], right["poses"]
    ctx.tool("robot.set_grips", left=1.0, right=1.0, hold_frames=int(open_hold))
    fc = ctx.tool("robot.get_frame_count")
    if isinstance(fc, dict) and fc.get("episode_over"):
        return {"route": "released", "evidence": f"episode over after opening: {fc}"}
    try:
        ctx.tool("robot.move_linear_both", left_pose=L["retreat"], right_pose=Rr["retreat"], speed_mps=0.06)
        ctx.tool("robot.wait_steps", frames=int(settle))
    except Exception as exc:   # the env ends the episode the moment the place latches
        fc = ctx.tool("robot.get_frame_count")
        if isinstance(fc, dict) and (fc.get("episode_over") or fc.get("task_complete")):
            return {"route": "released", "evidence": f"episode over during retreat/settle: {fc}"}
        raise RuntimeError(f"retreat failed: {exc}") from exc
    fc = ctx.tool("robot.get_frame_count")
    ev = f"frame count {fc}"
    log.info("release", extra={"data": {"evidence": ev}})
    return {"route": "released", "evidence": ev}
