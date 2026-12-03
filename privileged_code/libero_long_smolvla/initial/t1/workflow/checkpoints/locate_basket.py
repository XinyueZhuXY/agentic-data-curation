"""Evaluator-side diagnostics shared by this workflow's checkpoints.

Privileged ground truth is read here only, after a subgraph exits; nothing in
this module is graph dataflow.
"""

import numpy as np

ITEMS = ("butter_1", "cream_cheese_1")
HALF = np.array([0.061, 0.061])


def _pos(w, name):
    try:
        return np.asarray(w.body(name).position, dtype=float)
    except Exception:  # noqa: BLE001
        return None


def in_region(w, name):
    """The native In(item, basket_1_contain_region) test, approximated from the
    basket body (the region site sits 0.072 m above it, half-sizes from the briefing)."""
    b, p = _pos(w, "basket_1"), _pos(w, name)
    if b is None or p is None:
        return False
    site = b + np.array([0.0, 0.0, 0.0718])
    d = p - site
    return bool(abs(d[0]) < HALF[0] and abs(d[1]) < HALF[1] and -0.080 < d[2] < 0.070)


def scene(w):
    out = {}
    for n in ITEMS + ("basket_1", "milk_1", "orange_juice_1"):
        p = _pos(w, n)
        if p is not None:
            out[n] = [round(float(v), 4) for v in p]
    out["in_region"] = {n: in_region(w, n) for n in ITEMS}
    try:
        held = w.held_body()
        out["held"] = None if held is None else held.name
    except Exception as exc:  # noqa: BLE001
        out["held"] = f"err {exc}"
    try:
        r = w.robot()
        out["ee"] = [round(float(v), 4) for v in r.ee_position]
        out["grip"] = round(float(r.gripper_open_fraction), 3)
    except Exception:  # noqa: BLE001
        pass
    return out


def nearest_item(w, xy):
    best = None
    for n in ITEMS:
        p = _pos(w, n)
        if p is None:
            continue
        d = float(np.hypot(p[0] - xy[0], p[1] - xy[1]))
        if best is None or d < best[1]:
            best = (n, d)
    return best


# ---- locate_basket
from gap.runtime.verify import Checkpoint




def _err(w, o):
    c = (o or {}).get("container_obb") if isinstance(o, dict) else None
    b = scene(w).get("basket_1")
    if not c or b is None:
        return None
    return [float(c["center"]["x"]) - b[0], float(c["center"]["y"]) - b[1]]


def _pred(w, o=None):
    e = _err(w, o)
    return bool(e is not None and max(abs(e[0]), abs(e[1])) < 0.02)


def _diag(w, o=None):
    d = scene(w)
    e = _err(w, o)
    d["basket_err_xy"] = None if e is None else [round(v, 4) for v in e]
    return d


CHECKPOINTS = [
    Checkpoint(name="basket_centre", subgraph="locate_basket", predicate=_pred, validate=True, diagnostics_fn=_diag,
               rationale="the perceived basket centre is within 2 cm of the basket body"),
]
