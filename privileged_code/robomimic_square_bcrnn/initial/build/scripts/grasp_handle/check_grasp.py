"""Route on whether the jaws closed on the nut handle.

Held means the simulator reports BOTH fingers touching the nut. On this
connector robot.get_gripper (and the observation's gripper_fraction) return
the commanded jaw fraction -- 0.0 right after close_gripper whether or not the
handle is between the jaws -- so the jaw reading is not evidence of a grasp.
"""

import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    route: str
    left_contact: bool
    right_contact: bool
    touching: list


def run(ctx: NodeContext, object_name: str = "SquareNut") -> Output:
    contacts = ctx.tool("sim.get_contacts", entity=object_name) or {}
    touching = [str(t) for t in contacts.get("touching", [])]
    left = any(("leftfinger" in t or "finger_joint1" in t) for t in touching)
    right = any(("rightfinger" in t or "finger_joint2" in t) for t in touching)
    route = "held" if (left and right) else "missed"
    log.info("grasp_check", extra={"data": {"left": left, "right": right, "touching": touching[:6]}})
    return {"route": route, "left_contact": left, "right_contact": right, "touching": touching}
