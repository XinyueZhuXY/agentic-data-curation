"""Diagnostic checkpoint: the bottom drawer joint is past zero (LIBERO's Close predicate)."""
from gap.runtime.verify import Checkpoint


def _diag(w, o):
    return {"q": float(w.articulation("white_cabinet_1_bottom_level").position),
            "bowl": [float(v) for v in w.body("akita_black_bowl_1").position], "past_face_m": o.get("past_face_m"),
            "points_in_front": o.get("points_in_front")}


CHECKPOINTS = [
    Checkpoint(name="drawer_closed", subgraph="close_drawer",
               predicate=lambda w: w.articulation("white_cabinet_1_bottom_level").position > 0.0,
               rationale="bottom drawer qpos > 0", validate=True, diagnostics_fn=_diag),
]
