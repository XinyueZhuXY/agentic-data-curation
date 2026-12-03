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
SG_NAME = 'perceive_scene'
REQUIRE = ['cheese', 'soup', 'basket']
CLEAR_VIEW = False

import numpy as _np

def _xy(w, name):
    return _np.asarray(w.body(name).position, dtype=float)

def _obb_xy(o, key):
    ob = (o or {}).get(key) or {}
    c = ob.get("center") or {}
    return _np.array([c.get("x", _np.nan), c.get("y", _np.nan), c.get("z", _np.nan)], dtype=float)

sg = Subgraph(name=SG_NAME, skill="perceiving-objects-by-height")
sg.add_node("observe", type="tool", tool="robot.get_observation")
sg.add_node("perceive_by_height", type="script", script=f"scripts/{SG_NAME}/perceive_by_height.py",
            inputs={"cameras": Ref("observe.cameras"), "camera_name": "agentview", "require": REQUIRE})
sg.add_exit("found")
if CLEAR_VIEW:
    sg.add_node("clear_view", type="script", script=f"scripts/{SG_NAME}/clear_view.py", inputs={"lift_m": 0.12})
    sg.add_edge(START, "clear_view"); sg.add_edge("clear_view", "observe")
else:
    sg.add_edge(START, "observe")
sg.add_edge("observe", "perceive_by_height")
sg.add_edge("perceive_by_height", "found"); sg.add_edge("found", END)
sg.set_on_error("not_found")
sg.set_outputs(cheese_obb=Ref("perceive_by_height.cheese_obb"), soup_obb=Ref("perceive_by_height.soup_obb"),
               basket_obb=Ref("perceive_by_height.basket_obb"), obstacles=Ref("perceive_by_height.obstacles_json"),
               surface_z=Ref("perceive_by_height.surface_z"))

def _perc_diag(w, o):
    out = {}
    for key, body in (("cheese_obb", "cream_cheese_1"), ("soup_obb", "alphabet_soup_1"), ("basket_obb", "basket_1")):
        t = _xy(w, body); p = _obb_xy(o, key)
        out[key] = {"true": t.round(4).tolist(), "perceived": p.round(4).tolist(), "err_xy": (p[:2] - t[:2]).round(4).tolist()}
    return out

def _perc_ok(w, o):
    d = _perc_diag(w, o)
    keys = [k + "_obb" for k in REQUIRE if k != "basket"]
    return all(float(_np.hypot(*d[k]["err_xy"])) < 0.012 for k in keys)

sg.add_checkpoint("objects_localized", _perc_ok, diagnostics=_perc_diag, validate=True,
                  rationale="perceived item centres within 12 mm of truth (basket error is reported)")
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
