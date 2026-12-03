"""Diagnostic checkpoint: the bowl is between the jaws after the close."""
from gap.runtime.verify import Checkpoint


def _diag(w, o=None):
    b = w.body("akita_black_bowl_1")
    return {"bowl": [float(v) for v in b.position], "contacts": sorted(b.contacts)[:12],
            "grasped": bool(b.is_grasped()) if hasattr(b, "is_grasped") else None}


CHECKPOINTS = [
    Checkpoint(name="target_held", subgraph="grasp_bowl", predicate=lambda w: w.body("akita_black_bowl_1").is_grasped(),
               rationale="the jaws hold the bowl rim after close", validate=True, diagnostics_fn=_diag),
]
