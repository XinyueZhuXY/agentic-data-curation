"""Auto-generated checkpoint sidecar for subgraph `present_parts`.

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

sg = Subgraph(name="present_parts", skill="planning-held-object-motion")

def _diag(w, o):
    out = {}
    for role in ("peg", "socket"):
        try:
            b = w.body(role)
            out[role + "_pos"] = [float(b.x), float(b.y), float(b.z)]
        except Exception as exc:
            out[role + "_error"] = str(exc)[:200]
    try:
        out["dy_mm"] = 1000.0 * (float(w.body("peg").y) - float(w.body("socket").y))
        out["dz_mm"] = 1000.0 * (float(w.body("peg").z) - float(w.body("socket").z))
    except Exception:
        pass
    return out

sg.add_checkpoint(
    "parts_coaxial_in_air",
    lambda w, o: (abs(float(w.body("peg").y) - float(w.body("socket").y)) < 0.008
                  and abs(float(w.body("peg").z) - float(w.body("socket").z)) < 0.008
                  and float(w.body("peg").z) > 0.05 and float(w.body("socket").z) > 0.05),
    diagnostics=_diag,
    rationale="the coarse approach leaves the peg within the socket's 8 mm clearance of its axis, both in the air",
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
