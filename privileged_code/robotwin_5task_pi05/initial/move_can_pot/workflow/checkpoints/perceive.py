"""Postcondition of `perceive`: the camera estimate of the can matches the simulator (diagnostic)."""
import math

from gap.runtime.verify.checkpoints import Checkpoint


def _err(world, outputs):
    can = world.body("can").position
    c = outputs["can_center"]
    return math.hypot(c["x"] - float(can[0]), c["y"] - float(can[1]))


def _diag(world, outputs):
    can, pot = world.body("can").position, world.body("pot").position
    c, p = outputs["can_center"], outputs["pot_center"]
    return {"can_err_xy_m": [c["x"] - float(can[0]), c["y"] - float(can[1])],
            "pot_err_xy_m": [p["x"] - float(pot[0]), p["y"] - float(pot[1])],
            "arm_ok": (outputs["arm_id"] == 0) == (float(can[0]) < 0)}


CHECKPOINTS = [
    Checkpoint(name="can_located", subgraph="perceive",
               predicate=lambda w, o: _err(w, o) < 0.012 and (o["arm_id"] == 0) == (float(w.body("can").position[0]) < 0),
               rationale="the side grasp needs the can axis within ~1 cm and the arm on the can's side",
               validate=True, diagnostics_fn=_diag),
]
