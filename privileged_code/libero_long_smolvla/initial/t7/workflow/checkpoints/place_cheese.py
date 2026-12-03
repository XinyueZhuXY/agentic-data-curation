"""Auto-generated checkpoint sidecar for subgraph `place_cheese`.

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
SG_NAME = 'place_cheese'
BODY = 'cream_cheese_1'
OFFSET = [0.0, 0.0]
RIM_CLEAR = -0.05
OPEN_STEPS = 12

import numpy as _np

def _xy(w, name):
    return _np.asarray(w.body(name).position, dtype=float)

def _obb_xy(o, key):
    ob = (o or {}).get(key) or {}
    c = ob.get("center") or {}
    return _np.array([c.get("x", _np.nan), c.get("y", _np.nan), c.get("z", _np.nan)], dtype=float)

sg = Subgraph(name=SG_NAME, skill="transporting-objects")
sg.add_input("container_obb", type_name="OrientedBoundingBox")
sg.add_input("ee_pose_at_grasp", type_name="Se3Pose")
sg.add_input("surface_z", type_name="float")
sg.add_node("transport_move", type="script", script=f"scripts/{SG_NAME}/transport_descend_linear.py",
            inputs={"container_obb": Ref("in.container_obb"), "ee_pose_at_grasp": Ref("in.ee_pose_at_grasp"),
                    "surface_z": Ref("in.surface_z"), "offset_xy": OFFSET,
                    "rim_clearance_m": RIM_CLEAR})
sg.add_node("release", type="script", script=f"scripts/{SG_NAME}/place_release.py",
            inputs={"settle_steps": OPEN_STEPS})
sg.add_exit("placed")
sg.add_edge(START, "transport_move"); sg.add_edge("transport_move", "release"); sg.add_edge("release", "placed")
sg.add_edge("placed", END)
sg.set_on_error("blocked")
sg.set_outputs(place_position=Ref("transport_move.place_position"))

def _in_region(w, name):
    # basket_1_contain_region sits 72 mm above the basket body origin (briefing: site z 0.504 vs body 0.432)
    p = _np.asarray(w.body(name).position); c = _np.asarray(w.body("basket_1").position) + _np.array([0.0, 0.0, 0.072])
    return p, c

def _place_diag(w, o):
    p, c = _in_region(w, BODY)
    return {"obj": p.round(4).tolist(), "region_center": c.round(4).tolist(), "offset": (p - c).round(4).tolist()}

def _place_ok(w, o):
    p, c = _in_region(w, BODY)
    d = p - c
    return bool(abs(d[0]) < 0.061 and abs(d[1]) < 0.061 and -0.08 < d[2] < 0.07)

sg.add_checkpoint("in_basket", _place_ok, diagnostics=_place_diag, validate=True,
                  rationale="the released object's origin lies inside the basket contain region")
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
