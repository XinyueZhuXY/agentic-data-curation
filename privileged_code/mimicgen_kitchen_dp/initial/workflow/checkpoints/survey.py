"""Auto-generated checkpoint sidecar for subgraph `survey`.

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
sg = Subgraph(name='survey')

def _p(world, name):
    try:
        return [round(float(v), 4) for v in np.asarray(world.body(name).position, dtype=float)]
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        return str(exc)[:80]

def _truth(world):
    out = {k: _p(world, k) for k in ("Button1", "Stove1", "PotObject", "cube_bread", "ServingRegionRed")}
    out["hinge_pivot"] = [round(float(v), 4) for v in world.articulation("Button1_hinge").pivot]
    return out

sg.add_checkpoint("scene_truth", lambda w: True, diagnostics=_truth,
                  rationale="ground truth of the fixtures the survey localizes (diagnostic only)", validate=True)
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
