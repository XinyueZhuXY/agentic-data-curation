"""Checkpoint sidecar for subgraph `survey` (evaluator-side diagnostics only)."""

from __future__ import annotations

import numpy as np

from gap.runtime.verify import Checkpoint as _Checkpoint


def _pots(w):
    return [b for b in (w.body(n) for n in w.body_names()) if "moka_pot" in b.name and not b.is_region]


def _scene(w, o):
    d = {}
    for n in w.body_names():
        if any(k in n for k in ("moka", "stove", "finger", "cook")):
            b = w.body(n)
            d[n] = {"pos": np.round(b.position, 4).tolist(), "quat": np.round(b.quaternion_wxyz, 4).tolist(),
                    "lo": np.round(b.aabb_lower, 4).tolist(), "hi": np.round(b.aabb_upper, 4).tolist(),
                    "contacts": sorted(b.contacts)[:12]}
    d["articulations"] = {a: round(float(w.articulation(a).position), 4) for a in w.articulation_names()}
    r = w.robot()
    d["ee"] = np.round(r.ee_position, 4).tolist()
    d["grip"] = round(float(r.gripper_open_fraction), 4)
    held = w.held_body()
    d["held"] = held.name if held is not None else None
    d["outputs"] = {k: v for k, v in (o or {}).items() if isinstance(v, (dict, float, int))}
    return d


def _knobs_on_pots(w, o):
    pots = _pots(w)
    for key in ("first_knob", "second_knob"):
        k = o.get(key)
        if not k:
            return False
        xy = np.array([k["x"], k["y"]])
        if min(np.linalg.norm(p.position[:2] - xy) for p in pots) > 0.012:
            return False
    return True


CHECKPOINTS = [_Checkpoint(name="knobs_on_pot_axes", subgraph="survey", predicate=_knobs_on_pots,
                           diagnostics_fn=_scene, validate=True,
                           rationale="each perceived knob lies within 12 mm of a pot's true axis")]
