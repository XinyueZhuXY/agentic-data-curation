"""Verify the jaws closed on the object: both finger-tip bodies must be in
contact with it (robosuite's own grasp test is both pads touching)."""
import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    gripper_fraction: float
    touching: list
    held: bool
    route: str


def run(ctx: NodeContext, object_name: str, raise_on_fail: bool = True) -> Output:
    frac = float(ctx.tool("robot.get_gripper")["position"])
    c = ctx.tool("sim.get_contacts", entity=object_name)
    touching = list(c.get("touching", []))
    held = "gripper0_finger_joint1_tip" in touching and "gripper0_finger_joint2_tip" in touching
    logger.info("check_held", extra={"data": {"fraction": frac, "touching": touching}})
    if not held and not raise_on_fail:
        return {"gripper_fraction": frac, "touching": touching, "held": False, "route": "retry"}
    if not held:
        raise RuntimeError(f"grasp empty: finger tips not both on {object_name}; touching={touching} fraction={frac:.3f}")
    return {"gripper_fraction": frac, "touching": touching, "held": True, "route": "held"}
