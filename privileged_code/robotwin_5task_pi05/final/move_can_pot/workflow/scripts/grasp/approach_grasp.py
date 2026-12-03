"""Move the hand to the pre-grasp stand-off and in to the grasp pose.

Candidates (one per approach pitch) are tried in order; a planner refusal
moves nothing, so the next candidate starts from the same state. The jaws
start open (reset pose).
"""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    pitch_deg: float
    grasp: dict
    lift: dict
    frames: int
    reached_error_m: float


def _err(a: dict, b: dict) -> float:
    pa, pb = a["position"], b["position"]
    return sum((pa[k] - pb[k]) ** 2 for k in "xyz") ** 0.5


def run(ctx: NodeContext, arm_id: int, candidates: list) -> Output:
    errors = []
    for cand in candidates:
        try:
            ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=cand["pre"])
        except Exception as exc:  # noqa: BLE001 -- planner refusal: nothing moved
            errors.append(f"pitch {cand['pitch_deg']}: pre {exc}")
            continue
        ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=cand["grasp"])
        ee = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
        err = _err(ee, cand["grasp"])
        frames = int(ctx.tool("robot.get_frame_count")["frames"])
        logger.info("at grasp", extra={"data": {"pitch": cand["pitch_deg"], "err_m": err,
                                                "frames": frames, "refused": errors}})
        return {"pitch_deg": cand["pitch_deg"], "grasp": cand["grasp"], "lift": cand["lift"],
                "frames": frames, "reached_error_m": err}
    raise RuntimeError("no pre-grasp candidate reachable: " + "; ".join(errors))
