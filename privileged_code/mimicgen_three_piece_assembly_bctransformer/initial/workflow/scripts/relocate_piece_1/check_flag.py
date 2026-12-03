"""Read the adapter task flags and report them; raise if `flag` is false."""
import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    flags: dict


def run(ctx: NodeContext, flag: str) -> Output:
    flags = ctx.tool("sim.get_task_flags")["flags"]
    logger.info("flags", extra={"data": flags})
    if not flags.get(flag):
        p1 = ctx.tool("sim.get_object_pose", object_name="piece_1_root")["pose"]["position"]
        p2 = ctx.tool("sim.get_object_pose", object_name="piece_2_root")["pose"]["position"]
        b = ctx.tool("sim.get_object_pose", object_name="base_root")["pose"]["position"]
        raise RuntimeError(f"{flag} false: p1-b=({p1['x']-b['x']:.4f},{p1['y']-b['y']:.4f}) "
                           f"p2-p1=({p2['x']-p1['x']:.4f},{p2['y']-p1['y']:.4f}) p2z-bz-0.08={p2['z']-b['z']-0.08:.4f}")
    return {"flags": flags}
