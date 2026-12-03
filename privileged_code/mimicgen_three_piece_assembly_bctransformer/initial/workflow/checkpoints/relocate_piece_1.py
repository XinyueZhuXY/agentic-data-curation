"""Auto-generated checkpoint sidecar for subgraph `relocate_piece_1`.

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


def piece_1_reachable(w):
    import numpy as np
    p = _b(w, "piece_1")
    hb = w.held_body()
    return float(np.hypot(*np.asarray(p.xy)[:2])) < 0.66 and (hb is None or "piece_1" not in hb.name)


sg = Subgraph(name='relocate_piece_1', skill='generic')
sg.add_checkpoint('piece_1_reachable', piece_1_reachable, validate=True, rationale='exact postcondition of this subgraph, read from privileged state')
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
