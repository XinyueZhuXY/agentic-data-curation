"""Turn the hand to a target rotation where it stands, before translating.

A pitched grasp frame is far (in rotation) from the straight-down home wrist;
asking the controller for that rotation and a long, low translation in one
solve makes it trade one against the other near the edge of the reach. The
turn is done first, at the current - high, open - position.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    rotation_error_deg: float


def run(ctx: NodeContext, rotation: dict, accept_deg: float = 6.0) -> Output:
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    try:
        ctx.tool("robot.go_to_pose", pose={"position": ee["position"], "rotation": rotation})
    except Exception as exc:  # noqa: BLE001 - judged by the measured rotation below
        log.info("turn stalled", extra={"data": {"error": str(exc)[:300]}})
    got = ctx.tool("robot.get_ee_pose")["pose"]["rotation"]

    def r(q):
        return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]])

    err = float(np.degrees((r(got).inv() * r(rotation)).magnitude()))
    if err > accept_deg:
        raise RuntimeError(f"wrist turn stopped {err:.1f} deg from the grasp rotation")
    return {"rotation_error_deg": err}
