"""Lower the held pot straight down until its base sits on the burner.

The release height is aimed a hair below the burner top the survey measured,
so the base meets the burner while the jaws still hold the handle and nothing
falls when they open (a pot dropped even 6 mm off its handle skids ~1 cm
toward the handle on landing). Contact stops the hand short of that aim; the
servo then reports a stall, which here is the expected arrival and is logged,
not raised. Anything that stops the hand far above the aim is raised.
"""

import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    reached: dict
    short_m: float


def run(ctx: NodeContext, drop_position: dict, drop_rotation: dict, max_short_m: float = 0.02,
        max_steps: int = 40) -> Output:
    note = ""
    try:
        ctx.tool("robot.go_to_pose", pose={"position": dict(drop_position), "rotation": dict(drop_rotation)},
                 tolerance=0.003, max_steps=int(max_steps))
    except Exception as exc:  # contact with the burner ends the descent early
        note = str(exc)[:200]
    got = ctx.tool("robot.get_ee_pose")["pose"]
    short = float(got["position"]["z"]) - float(drop_position["z"])
    log.info("set_down", extra={"data": {"short_m": short, "stall": note}})
    if short > max_short_m:
        raise RuntimeError(f"set-down stopped {short * 1000:.0f} mm above the release aim: {note}")
    return {"reached": got, "short_m": short}
