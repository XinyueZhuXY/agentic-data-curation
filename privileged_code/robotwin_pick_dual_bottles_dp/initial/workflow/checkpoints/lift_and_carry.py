"""Checkpoint: both bottles end lifted and inside their target windows (the native rule, read early)."""

import numpy as np
from gap.runtime.verify import Checkpoint

TARGETS = {"bottle1": (-0.06, -0.105), "bottle2": (0.06, -0.105)}


def _diag(w, o=None):
    d = {}
    for body, (tx, ty) in TARGETS.items():
        p = np.asarray(w.body(body).position, dtype=float)
        d[body] = {"pos": [float(v) for v in p], "dx": float(p[0] - tx), "dy": float(p[1] - ty)}
    return d


def _ok(w, o=None):
    for body, (tx, ty) in TARGETS.items():
        p = np.asarray(w.body(body).position, dtype=float)
        if abs(p[0] - tx) > 0.1 or abs(p[1] - ty) > 0.1 or p[2] < 0.775:
            return False
    return True


CHECKPOINTS = [
    Checkpoint(name="bottles_held_at_targets", subgraph="lift_and_carry", predicate=_ok, diagnostics_fn=_diag,
               rationale="Base lifted >3.5 cm and both bottles within 10 cm of their targets in x and y.",
               validate=True),
]
