"""Auto-generated checkpoint sidecar for subgraph `grasp_pod`.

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

sg = Subgraph(name="grasp_pod", skill="generic")

def pod_held(world):
    return bool(_body(world, "coffee_pod").is_grasped())

def pod_state(world):
    p = _body(world, "coffee_pod")
    return {"pod_xyz": [round(float(v), 4) for v in (p.x, p.y, p.z)], "grasped": bool(p.is_grasped())}

sg.add_checkpoint("pod_held", pod_held, diagnostics=pod_state,
                  rationale="the jaws are in contact with the pod after closing", validate=True)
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
