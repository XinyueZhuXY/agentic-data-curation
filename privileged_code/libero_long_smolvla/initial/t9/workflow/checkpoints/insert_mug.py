"""Postcondition: the mug rests inside the microwave heating region, released."""

import numpy as np
from gap.runtime.verify import Checkpoint

# heating-region box (from the task's success predicate), relative to the microwave origin
_REGION_C = np.array([0.0, 0.01, 0.096])
_REGION_H = np.array([0.120, 0.084, 0.080])


def _diag(world, outputs=None):
    mug = world.body("white_yellow_mug_1")
    mw = world.body("microwave_1")
    rel = mug.position - mw.position
    out = {"mug_rel_mw": np.round(rel, 4).tolist(), "mug_quat": np.round(mug.quaternion_wxyz, 4).tolist(),
           "held": None if world.held_body() is None else world.held_body().name,
           "door": round(float(world.articulation("microwave_1_microjoint").position), 4)}
    if outputs and "origin_target" in outputs:
        t = outputs["origin_target"]
        out["target_err_mm"] = np.round((mug.position - np.array([t["x"], t["y"], t["z"]])) * 1000, 1).tolist()
    return out


def _inside(world, outputs=None):
    mug = world.body("white_yellow_mug_1")
    mw = world.body("microwave_1")
    d = mug.position - (mw.position + _REGION_C)
    lo = -_REGION_H - np.array([0.0, 0.0, 0.010])
    return bool(np.all(d > lo) and np.all(d < _REGION_H)) and world.held_body() is None


CHECKPOINTS = [
    Checkpoint(name="mug_in_cavity", subgraph="insert_mug", predicate=_inside,
               rationale="mug origin inside the heating region and no longer held", validate=True,
               diagnostics_fn=_diag)
]
