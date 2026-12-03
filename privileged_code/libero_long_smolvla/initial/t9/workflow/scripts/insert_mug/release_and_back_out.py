"""Open the jaws on the placed mug and back the hand out of the cavity.

The hand leaves the way it came in - backwards along its own approach axis -
so the fingers slide off the handle without dragging the mug, then rises to
``clear_z`` (above the open door's top edge) shifted toward the cavity's
far side so the long hand clears the door standing at the other side.
"""

import logging
from typing import TypedDict

from gap import NodeContext
from scipy.spatial.transform import Rotation

log = logging.getLogger(__name__)


class Output(TypedDict):
    backed_out: dict
    raised: dict


def run(ctx: NodeContext, retreat_pose: dict, clear_tcp_z: float, shift_x: float = 0.03, settle_steps: int = 6,
        tcp_offset_m: float = 0.107) -> Output:
    ctx.tool("robot.open_gripper", settle_steps=int(settle_steps))
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=retreat_pose)
    except Exception as exc:  # noqa: BLE001 - checked by the position read below
        log.info("back-out stalled", extra={"data": {"error": str(exc)[:300]}})
    out = ctx.tool("robot.get_ee_pose")["pose"]
    p = dict(out["position"])
    q = out["rotation"]
    approach_z = float(Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix()[2, 2])
    hand_z = float(clear_tcp_z) - tcp_offset_m * approach_z
    up = {"x": float(p["x"]) + shift_x, "y": float(p["y"]), "z": max(float(p["z"]), hand_z)}
    try:
        ctx.tool("robot.go_to_pose", pose={"position": up, "rotation": out["rotation"]})
    except Exception as exc:  # noqa: BLE001
        log.info("rise stalled", extra={"data": {"error": str(exc)[:300]}})
    got = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    log.info("released", extra={"data": {"backed_out": p, "raised": got}})
    return {"backed_out": p, "raised": got}
