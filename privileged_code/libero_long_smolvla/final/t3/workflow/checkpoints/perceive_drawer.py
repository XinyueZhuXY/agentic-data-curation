"""Diagnostic checkpoint: the perceived drawer front against the simulator's drawer joint.

The drawer front's outer face sits 0.075 m in front of the cabinet body origin at q=0
and moves with the joint along +y (measured on development seeds).
"""
from gap.runtime.verify import Checkpoint


def _true_front_y(w):
    base = w.body("white_cabinet_1").position
    q = w.articulation("white_cabinet_1_bottom_level").position
    return float(base[1] - 0.075 + q)


def _diag(w, o):
    return {"front_y_true": _true_front_y(w), "front_y_seen": o["front_point"]["y"],
            "q": float(w.articulation("white_cabinet_1_bottom_level").position),
            "cabinet": [float(v) for v in w.body("white_cabinet_1").position], "face_seen": o.get("face_point"),
            "floor_z": o.get("floor_z")}


CHECKPOINTS = [
    Checkpoint(name="drawer_front_localized", subgraph="perceive_drawer",
               predicate=lambda w, o: abs(o["front_point"]["y"] - _true_front_y(w)) < 0.01,
               rationale="drawer front panel within 1 cm", validate=True, diagnostics_fn=_diag),
]
