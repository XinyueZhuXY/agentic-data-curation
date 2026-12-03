"""Open the holding gripper so the can stands free (exit `placed`).

A few frames of hold after the jaws open let the can settle on the table
before the graph (and so the episode) ends.
"""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    exit: str
    frames: int


def run(ctx: NodeContext, arm_id: int, settle_frames: int = 8) -> Output:
    ctx.tool("robot.open_gripper", arm_id=arm_id)
    ctx.tool("robot.wait_steps", frames=settle_frames)
    frames = int(ctx.tool("robot.get_frame_count")["frames"])
    logger.info("released", extra={"data": {"frames": frames}})
    return {"exit": "placed", "frames": frames}
