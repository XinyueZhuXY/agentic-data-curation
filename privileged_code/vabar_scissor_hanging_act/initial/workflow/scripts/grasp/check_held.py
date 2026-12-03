"""After closing: the jaws must have stopped on the blade, not run to the mechanical stop."""
import logging
from typing import TypedDict

from gap import NodeContext

log = logging.getLogger(__name__)


class Output(TypedDict):
    gripper_fraction: float


def run(ctx: NodeContext, min_fraction: float = 0.03, max_fraction: float = 0.6) -> Output:
    g = ctx.tool("robot.get_gripper")
    frac = float(g["position"] if isinstance(g, dict) else g)
    log.info("grip", extra={"data": {"fraction": frac}})
    if not (min_fraction <= frac <= max_fraction):
        raise RuntimeError(f"gripper fraction {frac:.3f} outside [{min_fraction}, {max_fraction}]: nothing held")
    return {"gripper_fraction": frac}
