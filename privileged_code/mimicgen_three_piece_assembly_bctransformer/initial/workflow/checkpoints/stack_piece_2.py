"""Auto-generated checkpoint sidecar for subgraph `stack_piece_2`.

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
def _b(w, short):
    for n in (short, short + "_root"):
        if w.has_body(n):
            return w.body(n)
    return w.body(short)


def piece_2_on_piece_1(w):
    import numpy as np
    p1, p2, b = _b(w, "piece_1"), _b(w, "piece_2"), _b(w, "base")
    hb = w.held_body()
    return (float(np.linalg.norm(np.asarray(p2.xy) - np.asarray(p1.xy))) < 0.02
            and abs(float(p2.z) - (float(b.z) + 0.08)) < 0.02 and (hb is None or "piece_2" not in hb.name))


sg = Subgraph(name='stack_piece_2', skill='placing-held-feature')
sg.add_checkpoint('piece_2_on_piece_1', piece_2_on_piece_1, validate=True, rationale='exact postcondition of this subgraph, read from privileged state')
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
