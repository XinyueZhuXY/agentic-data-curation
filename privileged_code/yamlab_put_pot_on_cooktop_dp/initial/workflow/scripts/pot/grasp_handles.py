"""Execute the two-handed handle pinch: joint move to stand-offs above, straight down, straight in, close both."""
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


def _rot(P):
    from scipy.spatial.transform import Rotation as R
    q = P["rotation"]
    return R.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()


def _dump(ctx, d, tag):
    obs = ctx.tool("robot.get_observation")
    os.makedirs(d, exist_ok=True)
    from PIL import Image
    ims = [np.asarray(c["rgb"]) for c in obs["cameras"]]
    Image.fromarray(np.concatenate(ims, 1).astype(np.uint8)).save(os.path.join(d, tag + ".png"))


def run(ctx: NodeContext, left: dict, right: dict, approach_speed: float = 0.06, close_hold: int = 20,
        min_opening: float = 0.02, dump_dir: str = "") -> Output:
    L, Rr = left["poses"], right["poses"]
    ctx.tool("robot.set_grips", left=1.0, right=1.0, hold_frames=2)
    ctx.tool("robot.move_arms", left_pose=L["pre_high"], right_pose=Rr["pre_high"], max_joint_step=0.035)
    ctx.tool("robot.move_linear_both", left_pose=L["pre"], right_pose=Rr["pre"], speed_mps=0.08)
    if dump_dir:
        _dump(ctx, dump_dir, "a_pre")
        mid = lambda P: pl.pose(0.5 * (pl.pose_pos(P["pre"]) + pl.pose_pos(P["grasp"])), _rot(P["grasp"]))
        ctx.tool("robot.move_linear_both", left_pose=mid(L), right_pose=mid(Rr), speed_mps=float(approach_speed))
        _dump(ctx, dump_dir, "b_mid")
    ctx.tool("robot.move_linear_both", left_pose=L["grasp"], right_pose=Rr["grasp"], speed_mps=float(approach_speed))
    if dump_dir:
        _dump(ctx, dump_dir, "c_grasp")
    ctx.tool("robot.set_grips", left=0.0, right=0.0, hold_frames=int(close_hold))
    obs = ctx.tool("robot.get_observation")
    lo = float(obs["arms"][0]["finger_opening"]); ro = float(obs["arms"][1]["finger_opening"])
    errs = []
    for nm, i, P in (("left", 0, L), ("right", 1, Rr)):
        got = pl.pose_pos(obs["arms"][i]["ee_pose"]); want = pl.pose_pos(P["grasp"])
        errs.append(float(np.linalg.norm(got - want)))
    ev = f"finger openings L {lo:.3f} R {ro:.3f}; tcp errors {errs[0]*1000:.1f} / {errs[1]*1000:.1f} mm"
    log.info("grasp", extra={"data": {"evidence": ev}})
    route = "grasped" if (lo > min_opening and ro > min_opening) else "missed"
    return {"route": route, "left_opening": lo, "right_opening": ro, "evidence": ev}
