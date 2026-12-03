"""Auto-generated checkpoint sidecar for subgraph `transport_soup`.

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
def soup_in_basket(world):
    b, r = world.body("alphabet_soup_1_main"), world.body("basket_1_main")
    return abs(b.x - r.x) < 0.061 and abs(b.y - r.y) < 0.061


def placed_diagnostics(world):
    r = world.body("basket_1_main")
    return {n: {"offset_from_basket": [float(world.body(n).x - r.x), float(world.body(n).y - r.y),
                                       float(world.body(n).z - r.z)],
                "upright": bool(world.body(n).is_axis_aligned(local_axis="y", world_axis="z", tol_rad=0.3))}
            for n in ("alphabet_soup_1_main", "tomato_sauce_1_main")}


sg = Subgraph(name='transport_soup', skill='transporting-objects')
sg.add_checkpoint('in_basket_xy', soup_in_basket, diagnostics=placed_diagnostics, rationale='the alphabet soup origin is over the basket contain region', validate=True)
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
