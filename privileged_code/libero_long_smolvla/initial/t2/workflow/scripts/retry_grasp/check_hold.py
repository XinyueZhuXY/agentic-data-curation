"""Did the jaws close on the pot's lid knob? Lift a little and read the hand.

After the close, the hand rises ``lift_m`` straight up and the gripper's own
opening is read from a fresh observation: jaws that closed on the ~1 cm knob
stop ~1 cm apart, jaws that missed run to the stop (~0). The gap is the
difference of the two finger joint positions at the end of the arm's
proprioceptive state (the normalized ``gripper_fraction`` this connector reports
follows the command, not the fingers). Proprioception only; no scene state.
"""

import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    gripper_fraction: float
    jaw_gap_m: float
    lifted_pose: dict


def run(ctx: NodeContext, lift_m: float = 0.03, min_gap_m: float = 0.004) -> Output:
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    up = dict(cur["position"])
    up["z"] = float(up["z"]) + float(lift_m)
    ctx.tool("robot.go_to_pose_cartesian", pose={"position": up, "rotation": dict(cur["rotation"])})
    obs = ctx.tool("robot.get_observation")
    arm = obs["arms"][0]
    frac = float(arm["gripper_fraction"])
    fingers = [float(v) for v in list(arm["proprio_state"])[-2:]]
    gap = abs(fingers[0] - fingers[1])
    route = "held" if gap >= min_gap_m else "empty"
    log.info("hold", extra={"data": {"gripper_fraction": frac, "fingers": fingers, "jaw_gap_m": gap}})
    return {"route": route, "gripper_fraction": frac, "jaw_gap_m": gap, "lifted_pose": arm["ee_pose"]}
