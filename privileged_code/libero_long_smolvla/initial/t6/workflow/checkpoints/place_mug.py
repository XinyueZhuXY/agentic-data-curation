"""Auto-generated checkpoint sidecar for subgraph `place_mug`.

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


def pudding_beside_plate(world):
    p = world.body("chocolate_pudding_1")
    plate = world.body("plate_1")
    first = world.history()[0] if world.history() else world
    p0 = first.body("plate_1")
    plate_still = ((plate.x - p0.x) ** 2 + (plate.y - p0.y) ** 2) ** 0.5 < 0.005
    return (not p.is_grasped()) and plate_still and p.is_settled()


def place_diag(world):
    out = scene_diag(world)
    first = world.history()[0] if world.history() else world
    for n in ("plate_1", "chocolate_pudding_1", "porcelain_mug_1"):
        b, b0 = world.body(n), first.body(n)
        out[n + "_moved_m"] = round(((b.x - b0.x) ** 2 + (b.y - b0.y) ** 2) ** 0.5, 4)
    m, pl = world.body("porcelain_mug_1"), world.body("plate_1")
    out["mug_minus_plate_xy"] = [round(float(m.x - pl.x), 4), round(float(m.y - pl.y), 4)]
    return out


def mug_on_plate(world):
    m = world.body("porcelain_mug_1")
    pl = world.body("plate_1")
    return (not m.is_grasped()) and m.is_on(pl) and not world.body("chocolate_pudding_1").is_grasped()


sg = Subgraph(name="place_mug")
sg.add_checkpoint("mug_on_plate", mug_on_plate, diagnostics=place_diag, validate=True,
                  rationale="white mug released resting on the plate; diagnostics give its offset from the plate centre")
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
