"""Auto-generated checkpoint sidecar for subgraph `locate_parts`.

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

sg = Subgraph(name="locate_parts", skill="perceiving-objects-by-height")

def _xy(w, name):
    b = w.body(name)
    return float(b.x), float(b.y)

def _perc_err(w, o, role):
    part = (o or {}).get(role) or {}
    c = part.get("center")
    if not c:
        return 1.0
    x, y = _xy(w, role)
    return math.hypot(c[0] - x, c[1] - y)

def _diag(w, o):
    out = {}
    for role in ("peg", "socket"):
        try:
            b = w.body(role)
            out[role + "_true_xy"] = [float(b.x), float(b.y), float(b.z)]
            out[role + "_err_mm"] = 1000.0 * _perc_err(w, o, role)
        except Exception as exc:
            out[role + "_error"] = str(exc)[:200]
    return out

sg.add_checkpoint(
    "parts_localized",
    lambda w, o: _perc_err(w, o, "peg") < 0.004 and _perc_err(w, o, "socket") < 0.004,
    diagnostics=_diag,
    rationale="the camera-measured peg and socket centres are within 4 mm of the true ones",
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
