"""Raise the closed hand straight up with the can (exit `grasped`)."""

from __future__ import annotations

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    exit: str
    frames: int


def run(ctx: NodeContext, arm_id: int, lift: dict) -> Output:
    ctx.tool("robot.go_to_pose", arm_id=arm_id, pose=lift)
    frames = int(ctx.tool("robot.get_frame_count")["frames"])
    logger.info("lifted", extra={"data": {"frames": frames}})
    return {"exit": "grasped", "frames": frames}
