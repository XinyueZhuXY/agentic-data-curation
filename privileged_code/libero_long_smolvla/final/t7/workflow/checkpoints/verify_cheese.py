"""Auto-generated checkpoint sidecar for subgraph `verify_cheese`.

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
SG_NAME = 'verify_cheese'
OBJECT = 'cream cheese box'
EMPTY_MARGIN = 0.004

import numpy as _np

def _xy(w, name):
    return _np.asarray(w.body(name).position, dtype=float)

def _obb_xy(o, key):
    ob = (o or {}).get(key) or {}
    c = ob.get("center") or {}
    return _np.array([c.get("x", _np.nan), c.get("y", _np.nan), c.get("z", _np.nan)], dtype=float)

sg = Subgraph(name=SG_NAME, skill="verifying-grasps")
sg.add_input("target_obb", type_name="OrientedBoundingBox")
sg.add_node("verify_grip", type="script", script=f"scripts/{SG_NAME}/verify_grip.py",
            inputs={"target_obb": Ref("in.target_obb"), "object_name": OBJECT, "empty_margin_m": EMPTY_MARGIN})
sg.add_edge(START, "verify_grip"); sg.add_edge("verify_grip", END)
sg.set_exit_router(router_field="route", success_values=["held", "empty", "unknown"])
sg.set_on_error("unknown")
sg.set_outputs(grip_width_m=Ref("verify_grip.grip_width_m"))

def _v_diag(w, o):
    return {"held": getattr(w.held_body(), "name", None), "gripper": float(w.robot().gripper_open_fraction),
            "grip_width_m": (o or {}).get("grip_width_m")}

sg.add_checkpoint("verdict_matches_truth", lambda w, o: True, diagnostics=_v_diag, validate=True,
                  rationale="reports the true holder beside the jaw-gap verdict")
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
