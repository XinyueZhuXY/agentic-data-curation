"""Decide from the hand's own reading whether the jaws closed on the pod.

The pod is ~46 mm across at the pads, so closed jaws resting on it stand
well apart; jaws that ran to (near) the mechanical stop closed on air. The
finger opening is read from the arm's proprio state (finger joint positions,
metres per finger). Also records where the pod sits in the hand: the pod's
perceived axis minus the hand position at the grasp (the jaws centre it
across the closing axis; along the pads it stays where it was gripped).
"""

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    jaw_gap_m: float
    pod_in_hand: dict


def run(
    ctx: NodeContext,
    pod_top: dict,
    ee_pose_at_grasp: dict,
    min_gap_m: float = 0.030,
    max_gap_m: float = 0.060,
) -> Output:
    arm = ctx.tool("robot.get_observation")["arms"][0]
    prop = arm["proprio_state"]
    gap = float(abs(prop[6]) + abs(prop[7]))
    held = min_gap_m <= gap <= max_gap_m
    hp = ee_pose_at_grasp["position"]
    off = {"x": float(pod_top["x"]) - float(hp["x"]), "y": float(pod_top["y"]) - float(hp["y"]),
           "z": float(pod_top["z"]) - float(hp["z"])}           # pod top relative to the hand frame
    logger.info("grasp", extra={"data": {"jaw_gap_mm": round(gap * 1000, 1), "held": held,
                                         "pod_in_hand_mm": [round(off["x"] * 1000, 2), round(off["y"] * 1000, 2), round(off["z"] * 1000, 2)]}})
    if not held:
        raise RuntimeError(f"check_grasp: jaw gap {gap * 1000:.1f} mm outside [{min_gap_m * 1000:.0f}, "
                           f"{max_gap_m * 1000:.0f}] mm - the jaws did not close on the pod")
    return {"route": "held", "jaw_gap_m": gap, "pod_in_hand": off}
