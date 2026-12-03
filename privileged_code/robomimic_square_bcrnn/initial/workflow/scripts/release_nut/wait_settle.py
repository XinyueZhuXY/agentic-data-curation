"""Hold the hand still for a few control steps so a released nut can slide down the peg."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str


def run(ctx: NodeContext, steps: int = 5) -> Output:
    ctx.tool("robot.wait_steps", steps=int(steps))
    return {"route": "again"}
