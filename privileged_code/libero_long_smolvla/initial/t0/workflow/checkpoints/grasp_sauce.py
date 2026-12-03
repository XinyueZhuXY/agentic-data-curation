"""Auto-generated checkpoint sidecar for subgraph `grasp_sauce`.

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
def sauce_held(world):
    return world.body("tomato_sauce_1_main").is_grasped()


def held_diagnostics(world):
    return {n: {"pos": [float(world.body(n).x), float(world.body(n).y), float(world.body(n).z)],
                "grasped": bool(world.body(n).is_grasped())}
            for n in ("alphabet_soup_1_main", "tomato_sauce_1_main")}


sg = Subgraph(name='grasp_sauce', skill='grasping-direct-ik')
sg.add_checkpoint('target_held', sauce_held, diagnostics=held_diagnostics, rationale='the tomato sauce is in the gripper after close', validate=True)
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
