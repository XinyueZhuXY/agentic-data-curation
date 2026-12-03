"""Auto-generated checkpoint sidecar for subgraph `perceive_scene`.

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

sg = Subgraph(name="perceive_scene", skill="generic")

def holder_localized(world, outputs):
    h = _holder(world)
    c = outputs["holder_center"]
    return float(np.hypot(c["x"] - _xy(h)[0], c["y"] - _xy(h)[1])) < 0.002

def pod_localized(world, outputs):
    p = _body(world, "coffee_pod")
    t = outputs["pod_top"]
    return float(np.hypot(t["x"] - _xy(p)[0], t["y"] - _xy(p)[1])) < 0.0025

def perception_errors(world, outputs):
    h = _holder(world)
    p = _body(world, "coffee_pod")
    c, t = outputs["holder_center"], outputs["pod_top"]
    return {"holder_err_mm": [round((c["x"] - _xy(h)[0]) * 1000, 2), round((c["y"] - _xy(h)[1]) * 1000, 2)],
            "pod_err_mm": [round((t["x"] - _xy(p)[0]) * 1000, 2), round((t["y"] - _xy(p)[1]) * 1000, 2)],
            "yaw_deg": round(math.degrees(outputs["machine_yaw"]), 2)}

sg.add_checkpoint("holder_localized", holder_localized, diagnostics=perception_errors,
                  rationale="holder axis from the red rim fit is within 2 mm of the true holder", validate=True)
sg.add_checkpoint("pod_localized", pod_localized, diagnostics=perception_errors,
                  rationale="pod axis from the wall fit is within 2.5 mm of the true pod", validate=True)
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
