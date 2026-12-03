"""Guarded descent, release, straight-up retreat (descend_release_linear).

The descent goes to ``drop_pose`` with the wrist rotation held, but with a
step budget (``robot.go_to_pose`` with ``max_steps`` / ``tolerance``): when the
held object meets the surface a little early the servo stalls, and a stalled
servo would otherwise burn the episode's horizon before it gives up. Being
stopped short of the drop height by the support itself is the release
condition, so a stall here is logged and the jaws open anyway; only a stop
farther than ``max_short_m`` from the drop pose raises (something other than
the support is in the way). The jaws open (fully, or to ``open_fraction`` when a neighbour sits within a
finger's sweep) with a settle so the object lands,
then the wrist backs straight up ``retreat_m`` at the same rotation. No
return-home leg: the next subgraph starts from here.
"""

import logging
from typing import TypedDict

import numpy as np
from gap import NodeContext
from gap_core.errors import PlanningFailed
from gap_core.types import Se3Pose

log = logging.getLogger(__name__)


class Output(TypedDict):
    released_at_z: float
    short_of_drop_m: float


def run(
    ctx: NodeContext,
    drop_pose: Se3Pose,
    open_settle_steps: int = 10,
    retreat_m: float = 0.10,
    descend_max_steps: int = 40,
    descend_tolerance_m: float = 0.004,
    max_short_m: float = 0.04,
    open_fraction: float = 1.0,
) -> Output:
    try:
        ctx.tool("robot.go_to_pose", pose=drop_pose, tolerance=float(descend_tolerance_m),
                 max_steps=int(descend_max_steps))
    except Exception as exc:  # noqa: BLE001 - a stall on the support is the release condition
        log.info("descent stopped early", extra={"data": {"error": str(exc)[:300]}})
    at = ctx.tool("robot.get_ee_pose")["pose"]
    short = float(np.linalg.norm([at["position"][k] - drop_pose["position"][k] for k in ("x", "y", "z")]))
    if short > max_short_m:
        raise PlanningFailed(f"release: hand stopped {short * 1000:.0f} mm from the drop pose; not releasing")
    if open_fraction < 1.0:
        # Open only as wide as letting go needs, so a finger does not sweep
        # into a neighbour (the plate rim beside the pudding).
        ctx.tool("robot.set_grip", fraction=float(open_fraction), settle_steps=int(open_settle_steps))
    else:
        ctx.tool("robot.open_gripper", settle_steps=int(open_settle_steps))
    up = dict(at["position"])
    up["z"] = float(up["z"]) + float(retreat_m)
    try:
        ctx.tool("robot.go_to_pose", pose={"position": up, "rotation": dict(at["rotation"])},
                 tolerance=0.01, max_steps=40)
    except Exception as exc:  # noqa: BLE001 - the object is already released
        log.info("retreat stopped early", extra={"data": {"error": str(exc)[:300]}})
    return {"released_at_z": float(at["position"]["z"]), "short_of_drop_m": short}
