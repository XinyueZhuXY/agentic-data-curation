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
def soup_located(world, outputs):
    b = world.body("alphabet_soup_1_main")
    c = outputs["soup_obb"]["center"]
    return ((b.x - c["x"]) ** 2 + (b.y - c["y"]) ** 2) ** 0.5 < 0.012


def scene_diagnostics(world, outputs):
    d = {}
    for key, name in (("soup_obb", "alphabet_soup_1_main"), ("sauce_obb", "tomato_sauce_1_main"),
                      ("basket_obb", "basket_1_main")):
        b = world.body(name)
        c = (outputs.get(key) or {}).get("center") or {}
        d[name] = {"true": [float(b.x), float(b.y), float(b.z)],
                   "perceived": [c.get("x"), c.get("y"), c.get("z")],
                   "err_xy": (((b.x - c["x"]) ** 2 + (b.y - c["y"]) ** 2) ** 0.5) if c else None}
    return d


def sauce_located(world, outputs):
    b = world.body("tomato_sauce_1_main")
    c = outputs["sauce_obb"]["center"]
    return ((b.x - c["x"]) ** 2 + (b.y - c["y"]) ** 2) ** 0.5 < 0.012


def basket_located(world, outputs):
    b = world.body("basket_1_main")
    c = outputs["basket_obb"]["center"]
    return ((b.x - c["x"]) ** 2 + (b.y - c["y"]) ** 2) ** 0.5 < 0.012


sg = Subgraph(name='perceive_scene', skill='perceiving-objects-by-height')
sg.add_checkpoint('soup_located', soup_located, diagnostics=scene_diagnostics, rationale='perceived soup axis within 12 mm of the body origin', validate=True)
sg.add_checkpoint('sauce_located', sauce_located, diagnostics=scene_diagnostics, rationale='perceived sauce axis within 12 mm of the body origin', validate=True)
sg.add_checkpoint('basket_located', basket_located, diagnostics=scene_diagnostics, rationale='perceived basket centre within 12 mm of the body origin', validate=True)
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
