"""Diagnostic checkpoint: the perceived bowl centre against the simulator's bowl body."""
from gap.runtime.verify import Checkpoint


def _err(w, o):
    b = w.body("akita_black_bowl_1").position
    c = o["bowl_center"]
    return float(((c["x"] - b[0]) ** 2 + (c["y"] - b[1]) ** 2) ** 0.5)


def _diag(w, o):
    b = w.body("akita_black_bowl_1").position
    return {"bowl_true": [float(v) for v in b], "bowl_seen": o.get("bowl_center"), "xy_error_m": _err(w, o)}


CHECKPOINTS = [
    Checkpoint(name="bowl_localized", subgraph="perceive_bowl", predicate=lambda w, o: _err(w, o) < 0.01,
               rationale="rim-circle centre within 1 cm of the bowl body", validate=True, diagnostics_fn=_diag),
]
