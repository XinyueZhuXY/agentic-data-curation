"""Auto-generated checkpoint sidecar for subgraph `pot_to_serving`.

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
sg = Subgraph(name='pot_to_serving')

def _xy(b):
    return np.asarray(b.position, dtype=float)[:2]

def _state(world):
    pot, bread = world.body("PotObject"), world.body("cube_bread")
    return {"pot_xy": [round(float(v), 4) for v in _xy(pot)], "pot_z": round(float(pot.position[2]), 4),
            "bread_xy": [round(float(v), 4) for v in _xy(bread)], "bread_z": round(float(bread.position[2]), 4),
            "pot_contacts": sorted(pot.contacts), "bread_contacts": sorted(bread.contacts),
            "hinge": round(float(world.articulation("Button1_hinge").position), 4)}

def _served(w):
    pot, reg = w.body("PotObject"), w.body("ServingRegionRed")
    d = np.abs(np.asarray(pot.position, dtype=float) - np.asarray(reg.position, dtype=float))
    return bool(d[0] < 0.05 and d[1] < 0.10 and d[2] < 0.05) and "PotObject" in w.body("cube_bread").contacts

sg.add_checkpoint("pot_served", _served, diagnostics=_state,
                  rationale="pot centre inside the serving box test with the bread still in it", validate=True)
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
