"""Auto-generated checkpoint sidecar for subgraph `perceive_scene`.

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
def _pos(world, name):
    b = world.body(name)
    return {"x": round(float(b.x), 4), "y": round(float(b.y), 4), "z": round(float(b.z), 4),
            "top_z": round(float(b.top_z), 4), "bottom_z": round(float(b.bottom_z), 4)}


def scene_diag(world):
    out = {}
    for n in ("porcelain_mug_1", "plate_1", "chocolate_pudding_1", "red_coffee_mug_1"):
        try:
            out[n] = _pos(world, n)
            out[n]["grasped"] = bool(world.body(n).is_grasped())
        except Exception as e:  # noqa: BLE001
            out[n] = str(e)
    try:
        out["gripper_closed"] = bool(world.robot().gripper_is_closed())
    except Exception as e:  # noqa: BLE001
        out["gripper_closed"] = str(e)
    return out


def objects_undisturbed(world):
    return len(world.bodies_displaced(min_xy_m=0.01)) == 0


sg = Subgraph(name="perceive_scene")
sg.add_checkpoint("objects_undisturbed", objects_undisturbed, diagnostics=scene_diag, validate=True,
                  rationale="perception must not move anything; diagnostics carry the true poses to compare")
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
