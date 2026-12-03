"""Postcondition: the microwave door is shut (LIBERO close: joint above -0.005 rad)."""

import numpy as np
from gap.runtime.verify import Checkpoint


def _diag(world):
    mug = world.body("white_yellow_mug_1")
    mw = world.body("microwave_1")
    return {"door": round(float(world.articulation("microwave_1_microjoint").position), 4),
            "mug_rel_mw": np.round(mug.position - mw.position, 4).tolist()}


def _closed(world):
    return float(world.articulation("microwave_1_microjoint").position) > -0.005


CHECKPOINTS = [
    Checkpoint(name="door_closed", subgraph="close_door", predicate=_closed,
               rationale="door joint within 5 mrad of shut", validate=True, diagnostics_fn=_diag)
]
