"""Checkpoint sidecar for subgraph `verify_standing` (evaluator-side diagnostics only; never a policy input)."""

from __future__ import annotations

import numpy as np

from gap.runtime.verify import Checkpoint as _Checkpoint

SG = "verify_standing"


def _peg(world):
    names = world.body_names()
    name = next((n for n in names if "peg" in n.lower()), None)
    return (world.body(name) if name else None), names


def _axis(b):
    w, x, y, z = [float(v) for v in b.quaternion_wxyz]
    # local x axis of the peg in the world
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])


def _diag(world, outputs=None):
    b, names = _peg(world)
    d = {"bodies": names}
    if b is None:
        return d
    d["peg_pos"] = [round(float(v), 4) for v in b.position]
    d["peg_axis"] = [round(float(v), 4) for v in _axis(b)]
    d["peg_contacts"] = sorted(b.contacts)[:8]
    r = world.robot() if hasattr(world, "robot") else None
    try:
        d["ee"] = [round(float(v), 4) for v in r.ee_position]
    except Exception:
        pass
    o = outputs or {}
    try:
        if "peg_center" in o:
            c = o["peg_center"]
            d["center_err_x_mm"] = round(1000 * float(c["x"] - b.position[0]), 2)
            d["center_err_y_mm"] = round(1000 * float(c["y"] - b.position[1]), 2)
            ax = _axis(b)
            d["axis_err_deg"] = round(float(np.degrees(np.arccos(min(1.0, abs(ax[0] * o["peg_axis"]["x"] + ax[1] * o["peg_axis"]["y"]))))), 2)
        if "grasp_pose" in o:
            g = o["grasp_pose"]["position"]
            d["grasp_from_center_mm"] = round(1000 * float(np.hypot(g["x"] - b.position[0], g["y"] - b.position[1])), 2)
    except Exception as exc:
        d["diag_err"] = str(exc)
    return d


def _pred(world, outputs=None):
    b, _ = _peg(world)
    if b is None:
        return False
    if SG == "locate_peg":
        c = (outputs or {}).get("peg_center")
        return c is not None and float(np.hypot(c["x"] - b.position[0], c["y"] - b.position[1])) < 0.01
    if SG == "grasp_peg":
        return any(("finger" in c) or ("panda" in c) for c in b.contacts)
    ax = _axis(b)
    return abs(ax[2]) > np.cos(0.08) and abs(float(b.position[2]) - 0.12) < 0.005


CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(name=f"{SG}_post", subgraph=SG, predicate=_pred, diagnostics_fn=_diag,
                rationale="privileged peg pose at subgraph exit, for debugging", validate=True),
]
