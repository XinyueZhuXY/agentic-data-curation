"""Auto-generated checkpoint sidecar for subgraph `grasp_parts`.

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

sg = Subgraph(name="grasp_parts", skill="picking-objects-by-axis")

def _diag(w, o):
    out = {}
    for role in ("peg", "socket"):
        try:
            b = w.body(role)
            out[role + "_pos"] = [float(b.x), float(b.y), float(b.z)]
        except Exception as exc:
            out[role + "_error"] = str(exc)[:200]
    return out

sg.add_checkpoint(
    "both_parts_lifted",
    lambda w, o: float(w.body("peg").z) > 0.04 and float(w.body("socket").z) > 0.05,
    diagnostics=_diag,
    rationale="after the lift both parts hang in their hands well above the table",
    validate=True,
)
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
