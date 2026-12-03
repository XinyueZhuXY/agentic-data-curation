"""v3: done-check after a press from the task's own success check (privileged sim.get_success).

Why privileged: the vision verify needed the pressing arm to go home to clear the view, and that
'press -> go home -> stop' pattern taught the policy to retreat and idle after a press that did
not flip the switch. The press itself stays vision-driven; only the done-check reads the simulator,
so the arm never has to leave the switch to look, and a failed press is followed directly by a
second, deeper press from the stand-off.
"""
from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str


def _ok(r: Any) -> bool:
    if isinstance(r, dict):
        for k in ("success", "succeeded", "ok", "value"):
            if k in r:
                return bool(r[k])
    return bool(r)


def run(ctx: NodeContext, frames: int = 4) -> Output:
    ctx.tool("robot.wait_steps", frames=int(frames))
    return {"route": "flipped" if _ok(ctx.tool("sim.get_success")) else "not_flipped"}
