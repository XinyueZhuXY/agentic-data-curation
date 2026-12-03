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


# ---- survey
from gap.runtime.verify import Checkpoint




def _target(o):
    t = (o or {}).get("target_obb") if isinstance(o, dict) else None
    return None if not t else (float(t["center"]["x"]), float(t["center"]["y"]))


def _pred(w, o=None):
    t = _target(o)
    if t is None:
        return True
    hit = nearest_item(w, t)
    return bool(hit and hit[1] < 0.02)


def _diag(w, o=None):
    d = scene(w)
    t = _target(o)
    if t is not None:
        hit = nearest_item(w, t)
        d["target_xy"] = [round(t[0], 4), round(t[1], 4)]
        d["target_err_m"] = None if hit is None else [hit[0], round(hit[1], 4)]
    return d


CHECKPOINTS = [
    Checkpoint(name="target_is_an_item", subgraph="survey", predicate=_pred, validate=True, diagnostics_fn=_diag,
               rationale="the selected blob is within 2 cm of the butter or the cream cheese"),
]
