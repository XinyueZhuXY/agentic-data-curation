"""Auto-generated checkpoint sidecar for subgraph `grasp_handle`.

Do not edit. The original builder block is preserved verbatim
below so the harness can re-exec it and capture predicate
lambdas with their original closure cells.
"""

from __future__ import annotations

import math

import numpy as np

from gap.builder import Subgraph, Ref, START, END
from gap.runtime.verify import Checkpoint as _Checkpoint

# --- original builder block ---
def target_held(world) -> bool:
    nut = None
    for name in world.body_names():
        if "SquareNut" in name:
            nut = world.body(name)
            break
    if nut is None:
        return False
    # Both jaws on the nut. (The robot view's gripper fraction is the commanded
    # value on this connector, 0.0 right after a close, so it is not used.)
    touching = [str(c) for c in (nut.contacts or ())]
    left = any("leftfinger" in c or "finger_joint1" in c for c in touching)
    right = any("rightfinger" in c or "finger_joint2" in c for c in touching)
    return left and right


def held_diag(world) -> dict:
    out = {}
    for name in world.body_names():
        if "SquareNut" in name:
            nut = world.body(name)
            out = {"nut": name, "pos": [round(float(v), 4) for v in nut.position],
                   "contacts": sorted(str(c) for c in (nut.contacts or ()))[:8]}
            break
    out["gripper_open_fraction"] = float(world.robot().gripper_open_fraction)
    for name in ("gripper0_right_finger_joint1_tip", "gripper0_right_finger_joint2_tip",
                 "gripper0_right_eef"):
        if world.has_body(name):
            out[name] = [round(float(v), 4) for v in world.body(name).position]
    out["ee_position"] = [round(float(v), 4) for v in world.robot().ee_position]
    return out


sg = Subgraph(name='grasp_handle', skill='grasping-direct-ik')
sg.add_checkpoint('target_held', target_held, diagnostics=held_diag, rationale='after close the nut touches the gripper and the jaws are not shut', validate=True)
# --- end original builder block ---

CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(
        name=_c.name,
        subgraph=sg.name,
        predicate=_c.predicate,
        diagnostics_fn=_c.diagnostics,
        rationale=_c.rationale,
        validate=_c.validate,
        weight=_c.weight,
    )
    for _c in sg._checkpoints
]
