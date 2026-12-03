"""Auto-generated checkpoint sidecar for subgraph `insert_piece_1`.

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


def piece_1_in_base(w):
    import numpy as np
    p1, b = _b(w, "piece_1"), _b(w, "base")
    hb = w.held_body()
    return float(np.linalg.norm(np.asarray(p1.xy) - np.asarray(b.xy))) < 0.02 and (hb is None or "piece_1" not in hb.name)


sg = Subgraph(name='insert_piece_1', skill='placing-held-feature')
sg.add_checkpoint('piece_1_in_base', piece_1_in_base, validate=True, rationale='exact postcondition of this subgraph, read from privileged state')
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
