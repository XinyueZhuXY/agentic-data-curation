"""A pose straight above the hand, high enough that the hand stands clear of
every object on the bench in the scene camera's view (re-survey before a retry)."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    pose: dict


def run(ctx: NodeContext, park_z: float = 0.40) -> Output:
    cur = ctx.tool("robot.get_ee_pose")["pose"]
    pos = dict(cur["position"])
    pos["z"] = max(float(pos["z"]), float(park_z))
    return {"pose": {"position": pos, "rotation": dict(cur["rotation"])}}
