"""Auto-generated checkpoint sidecar for subgraph `release_nut`.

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
def native_success(world) -> bool:
    nut = None
    for name in world.body_names():
        if "SquareNut" in name:
            nut = world.body(name)
            break
    if nut is None:
        return False
    x, y, z = (float(v) for v in nut.position)
    # world z < 0.870  <=>  base-frame z < 0.870 - 0.912
    return abs(x - 0.79) < 0.03 and abs(y - 0.10) < 0.03 and z < 0.870 - 0.912


def nut_peg_diag(world) -> dict:
    out = {}
    for name in world.body_names():
        if "SquareNut" in name:
            nut = world.body(name)
            x, y, z = (float(v) for v in nut.position)
            out = {"nut": name, "pos": [round(x, 4), round(y, 4), round(z, 4)],
                   "dx": round(x - 0.79, 4), "dy": round(y - 0.10, 4),
                   "quat_wxyz": [round(float(v), 4) for v in nut.quaternion_wxyz]}
            break
    out["bodies"] = [n for n in world.body_names() if "peg" in n or "Nut" in n][:6]
    out["gripper_open_fraction"] = float(world.robot().gripper_open_fraction)
    return out


sg = Subgraph(name='release_nut', skill='executing-feature-mating')
sg.add_checkpoint('native_success', native_success, diagnostics=nut_peg_diag, rationale='robomimic Square success: nut on peg1 below 0.870 m world and released', validate=True)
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
