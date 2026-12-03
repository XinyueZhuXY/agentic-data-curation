"""Auto-generated checkpoint sidecar for subgraph `insert_pod`.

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

def _body(world, *frags):
    for n in world.body_names():
        if all(f in n for f in frags):
            return world.body(n)
    raise KeyError(f"no body matching {frags}")

def _xy(b):
    return np.asarray(b.xy, dtype=float).reshape(-1)[:2]

def _holder(world):
    names = list(world.body_names())
    for frags in (("pod_holder_root",), ("pod_holder", "body"), ("pod_holder",), ("holder",)):
        for n in names:
            if all(f in n for f in frags):
                return world.body(n)
    raise KeyError(f"no holder body among {names}")

sg = Subgraph(name="insert_pod", skill="generic")

def pod_seated(world):
    p = _body(world, "coffee_pod")
    h = _holder(world)
    d = float(np.hypot(*(_xy(p) - _xy(h))))
    return d <= 0.0052 and float(p.z) - 0.0231 >= float(h.z) - 0.028

def seat_state(world):
    p = _body(world, "coffee_pod")
    h = _holder(world)
    return {"pod_minus_holder_mm": [round((float(a) - float(b)) * 1000, 1) for a, b in ((p.x, h.x), (p.y, h.y), (p.z, h.z))]}

sg.add_checkpoint("pod_seated", pod_seated, diagnostics=seat_state,
                  rationale="pod inside the holder on both axes (the success predicate's pod terms)", validate=True)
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
