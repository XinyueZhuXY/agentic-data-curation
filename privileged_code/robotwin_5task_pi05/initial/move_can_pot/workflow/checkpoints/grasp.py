"""Postcondition of `grasp`: the can is held, lifted off the table and still upright (diagnostic)."""
import math

import numpy as np

from gap.runtime.verify.checkpoints import Checkpoint

TABLE_Z = 0.74


def _tilt_deg(body):
    w, x, y, z = (float(v) for v in body.quaternion_wxyz)
    # the can model's own +y is its axis (upright pose qpos [0.5, 0.5, 0.5, 0.5])
    up = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    return math.degrees(math.acos(max(-1.0, min(1.0, float(up[2])))))


def _diag(world, outputs):
    can = world.body("can")
    return {"can_z": float(can.position[2]), "tilt_deg": _tilt_deg(can),
            "pot_xy": [float(v) for v in world.body("pot").position[:2]]}


CHECKPOINTS = [
    Checkpoint(name="can_lifted", subgraph="grasp",
               predicate=lambda w, o: float(w.body("can").position[2]) > TABLE_Z + 0.02 and _tilt_deg(w.body("can")) < 10,
               rationale="the carry needs the can held clear of the table and upright in the jaws",
               validate=True, diagnostics_fn=_diag),
]
