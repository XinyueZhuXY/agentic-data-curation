"""Postcondition for verify_yellow_b: the mug stands on its plate (evaluator-side only)."""

import numpy as np
from gap.runtime.verify.checkpoints import Checkpoint

MUG, PLATE = "white_yellow_mug_1", "plate_2"


def _state(world):
    m, p = world.body(MUG), world.body(PLATE)
    mid = 0.5 * (np.asarray(m.aabb_lower) + np.asarray(m.aabb_upper))
    off = float(np.hypot(*(mid[:2] - np.asarray(p.position)[:2])))
    return m, p, off


def _pred(world):
    m, p, off = _state(world)
    dz = float(np.asarray(m.position)[2] - np.asarray(p.position)[2])
    return bool(off < 0.05 and -0.01 < dz < 0.03)


def _diag(world):
    m, p, off = _state(world)
    return {"mug_pos": np.asarray(m.position).round(4).tolist(), "plate_pos": np.asarray(p.position).round(4).tolist(),
            "aabb_mid_offset_m": round(off, 4), "mug_contacts": sorted(m.contacts)[:8],
            "mug_quat_wxyz": np.asarray(m.quaternion_wxyz).round(4).tolist()}


CHECKPOINTS = [
    Checkpoint(name="mug_on_plate", subgraph="verify_yellow_b", predicate=_pred, validate=True, diagnostics_fn=_diag,
               rationale="the mug's footprint centre is within 5 cm of its plate and it rests on it"),
]
