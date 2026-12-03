"""Checkpoint: the camera-measured bottle axes agree with the evaluator's bottle poses."""

import numpy as np
from gap.runtime.verify import Checkpoint


def _err(w, o):
    out = {}
    for side, body in (("left", "bottle1"), ("right", "bottle2")):
        b = (o or {}).get(f"{side}_bottle") or {}
        b = b.get("center") or {}
        if "x" not in b:
            out[side] = None
            continue
        p = np.asarray(w.body(body).position, dtype=float)
        out[side] = float(np.hypot(b["x"] - p[0], b["y"] - p[1]))
    return out


def _ok(w, o):
    e = _err(w, o)
    return all(v is not None and v < 0.015 for v in e.values())


def _diag(w, o):
    d = {"xy_error_m": _err(w, o)}
    for body in ("bottle1", "bottle2"):
        d[body] = [float(v) for v in np.asarray(w.body(body).position)]
    d["perceived"] = {k: (o or {}).get(k) for k in ("left_bottle", "right_bottle")}
    return d


CHECKPOINTS = [
    Checkpoint(name="bottle_axes_within_15mm", subgraph="perceive_bottles", predicate=_ok, diagnostics_fn=_diag,
               rationale="Both grasps are aimed at the measured axes; an axis off by more than ~1.5 cm puts a "
                         "finger into the bottle on the approach.", validate=True),
]
