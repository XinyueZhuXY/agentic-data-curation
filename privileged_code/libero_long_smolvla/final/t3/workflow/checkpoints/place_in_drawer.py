"""Diagnostic checkpoint: the released bowl rests inside the open drawer."""
from gap.runtime.verify import Checkpoint


def _rel(w):
    b = w.body("akita_black_bowl_1").position
    base = w.body("white_cabinet_1").position
    q = w.articulation("white_cabinet_1_bottom_level").position
    # drawer region site: cabinet origin + (0.0033, q - 0.147 + 0.15 ...) -> measured as front + 0.089
    site_y = base[1] - 0.075 + q + 0.089
    return float(b[0] - base[0]), float(b[1] - site_y), float(b[2])


def _diag(w, o):
    dx, dy, z = _rel(w)
    return {"bowl": [float(v) for v in w.body("akita_black_bowl_1").position], "dx_from_cabinet": dx,
            "dy_from_region": dy, "bowl_z": z, "target": o.get("bowl_target"),
            "q": float(w.articulation("white_cabinet_1_bottom_level").position)}


CHECKPOINTS = [
    Checkpoint(name="bowl_in_drawer", subgraph="place_in_drawer",
               predicate=lambda w: abs(_rel(w)[0]) < 0.09 and abs(_rel(w)[1]) < 0.07 and _rel(w)[2] < 0.03,
               rationale="bowl inside the drawer region and down on its floor", validate=True, diagnostics_fn=_diag),
]
