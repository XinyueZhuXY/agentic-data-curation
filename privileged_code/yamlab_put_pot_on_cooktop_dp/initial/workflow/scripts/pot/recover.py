"""Recover from a missed or lost grasp: open both hands, back the fingers out of the handle loops along the
approach line, lift clear, and return both arms to their start joints so the cameras see the pot again."""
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
    evidence: str


def run(ctx: NodeContext, back: float = 0.08, up: float = 0.06) -> Output:
    ctx.tool("robot.set_grips", left=1.0, right=1.0, hold_frames=20)
    obs = ctx.tool("robot.get_observation")
    notes = []
    targets = {}
    for i, key in ((0, "left_pose"), (1, "right_pose")):
        ee = obs["arms"][i]["ee_pose"]
        p = pl.pose_pos(ee)
        q = ee["rotation"]
        from scipy.spatial.transform import Rotation as R
        Rm = R.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()
        d = Rm[:, 2]
        targets[key] = pl.pose(p - back * d + [0, 0, up], Rm)
    try:
        ctx.tool("robot.move_linear_both", left_pose=targets["left_pose"], right_pose=targets["right_pose"], speed_mps=0.06)
    except Exception as exc:     # an unreachable back-off line is not fatal: go home in joint space
        notes.append(f"back-off skipped: {str(exc)[:120]}")
    ctx.tool("robot.go_home", arm_id="both", max_joint_step=0.035)
    ctx.tool("robot.wait_steps", frames=20)
    ev = "recovered to start joints" + (f" ({'; '.join(notes)})" if notes else "")
    log.info("recover", extra={"data": {"evidence": ev}})
    return {"route": "recovered", "evidence": ev}
