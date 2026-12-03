"""Postcondition of `place`: the can stands beside the pot on its own side (diagnostic only).

Mirrors the task's check from privileged poses; the native success predicate
is what counts.
"""
import math

import numpy as np

from gap.runtime.verify.checkpoints import Checkpoint


def _tilt_deg(body):
    w, x, y, z = (float(v) for v in body.quaternion_wxyz)
    up = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    return math.degrees(math.acos(max(-1.0, min(1.0, float(up[2])))))


def _diag(world, outputs):
    can, pot = world.body("can"), world.body("pot")
    return {"dx": float(can.position[0] - pot.position[0]), "dy": float(can.position[1] - pot.position[1]),
            "can_z": float(can.position[2]), "tilt_deg": _tilt_deg(can),
            "pot_xy": [float(v) for v in pot.position[:2]]}


def _beside(world, outputs):
    d = _diag(world, outputs)
    return 0.0 < abs(d["dx"]) < 0.2 and abs(d["dy"]) < 0.035 and d["tilt_deg"] < 15 and d["can_z"] < 0.75


def _pot_still(world, outputs):
    return max(abs(float(v)) for v in world.body("pot").position[:2]) < 0.005


CHECKPOINTS = [
    Checkpoint(name="can_beside_pot", subgraph="place", predicate=_beside,
               rationale="the task's geometry: beside the pot along x, aligned in y, upright, on the table",
               validate=True, diagnostics_fn=_diag),
    Checkpoint(name="pot_undisturbed", subgraph="place", predicate=_pot_still,
               rationale="the pot is free to slide; a nudge means the carry touched it",
               validate=True, diagnostics_fn=_diag),
]
