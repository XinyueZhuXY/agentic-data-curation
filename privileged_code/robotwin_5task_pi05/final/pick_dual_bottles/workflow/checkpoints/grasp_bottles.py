"""Checkpoint: after the jaws close, both bottles still stand where they were measured (not pushed or tipped)."""

import numpy as np
from gap.runtime.verify import Checkpoint


def _tilt_deg(q):
    # bottles stand with the model's own axis (local y) along world z
    w, x, y, z = q
    yz = 2 * (y * z + w * x)
    yy = 1 - 2 * (x * x + z * z)
    up = np.array([2 * (x * y - w * z), yy, yz])
    return float(np.degrees(np.arccos(np.clip(up[2] / (np.linalg.norm(up) + 1e-12), -1, 1))))


def _diag(w, o=None):
    d = {}
    for body in ("bottle1", "bottle2"):
        b = w.body(body)
        d[body] = {"pos": [float(v) for v in b.position], "tilt_deg": _tilt_deg([float(v) for v in b.quaternion_wxyz])}
    return d


def _ok(w, o=None):
    return all(v["tilt_deg"] < 10.0 and v["pos"][2] < 0.76 for v in _diag(w).values())


CHECKPOINTS = [
    Checkpoint(name="bottles_upright_in_jaws", subgraph="grasp_bottles", predicate=_ok, diagnostics_fn=_diag,
               rationale="A bottle tipped by the approach or the close is lost on the lift.", validate=True),
]
