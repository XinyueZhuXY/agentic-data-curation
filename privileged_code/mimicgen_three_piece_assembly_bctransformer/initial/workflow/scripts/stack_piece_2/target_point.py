"""Live target point for the held part's root: the target body's root xy plus
a height above the target root (or an absolute height).  Re-read every call
(all bodies are free).

`bias_gain` > 0 adds that fraction of the held part's current xy residual to
the point, so a later mate round over-commands slightly and cancels the OSC
servo's steady-state offset (measured ~3-5 mm near the reach limit)."""
import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    point: list


def run(ctx: NodeContext, target_name: str, root_z_above_target: float = 0.0,
        absolute_root_z: float | None = None, held_name: str = "", bias_gain: float = 0.0) -> Output:
    t = ctx.tool("sim.get_object_pose", object_name=target_name)["pose"]["position"]
    z = float(absolute_root_z) if absolute_root_z is not None else float(t["z"]) + float(root_z_above_target)
    x, y = float(t["x"]), float(t["y"])
    if held_name and bias_gain > 0:
        h = ctx.tool("sim.get_object_pose", object_name=held_name)["pose"]["position"]
        x += bias_gain * (x - float(h["x"]))
        y += bias_gain * (y - float(h["y"]))
    return {"point": [x, y, z]}
