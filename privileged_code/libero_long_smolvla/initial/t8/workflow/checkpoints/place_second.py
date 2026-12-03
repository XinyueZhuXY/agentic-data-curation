"""Checkpoint sidecar for subgraph `place_second` (evaluator-side diagnostics only)."""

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


def _on_plate(w, o):
    # a pot standing on the burner plate has its base 30 mm above the table (body origin z ~0.085)
    stove = w.body("flat_stove_1")
    ok = [p for p in _pots(w) if abs(float(p.position[2]) - 0.0846) < 0.006
          and stove.aabb_lower[0] < p.position[0] < stove.aabb_upper[0]
          and stove.aabb_lower[1] < p.position[1] < stove.aabb_upper[1]]
    return len(ok) >= 2 and w.held_body() is None


CHECKPOINTS = [_Checkpoint(name="pots_on_plate", subgraph="place_second", predicate=_on_plate, diagnostics_fn=_scene,
                           validate=True, rationale="the released pot(s) rest on the burner plate")]
