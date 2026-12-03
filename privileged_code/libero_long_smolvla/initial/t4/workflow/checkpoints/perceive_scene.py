"""Postconditions for perceive_scene: each perceived mug / plate lies on its ground-truth body.

Evaluator-side only: the harness evaluates these against privileged state when the
subgraph exits; nothing here reaches the graph.
"""

import numpy as np
from gap.runtime.verify.checkpoints import Checkpoint

PAIRS = {
    "white_mug_obb": "porcelain_mug_1",
    "yellow_mug_obb": "white_yellow_mug_1",
    "left_plate_obb": "plate_1",
    "right_plate_obb": "plate_2",
}


def _body(world, stem):
    for name in (stem, stem + "_main"):
        if world.has_body(name):
            return world.body(name)
    cands = [n for n in world.body_names() if n.startswith(stem)]
    return world.body(cands[0]) if cands else None


def _errors(world, outputs):
    errs = {}
    for key, stem in PAIRS.items():
        obb = (outputs or {}).get(key)
        b = _body(world, stem)
        if not obb or b is None:
            errs[key] = None
            continue
        c = np.array([obb["center"]["x"], obb["center"]["y"]])
        mid = 0.5 * (np.asarray(b.aabb_lower) + np.asarray(b.aabb_upper))
        errs[key] = {
            "vs_pos_xy": (c - np.asarray(b.position)[:2]).round(4).tolist(),
            "vs_aabb_mid_xy": (c - mid[:2]).round(4).tolist(),
            "gt_pos": np.asarray(b.position).round(4).tolist(),
            "gt_aabb": [np.asarray(b.aabb_lower).round(4).tolist(), np.asarray(b.aabb_upper).round(4).tolist()],
            "gt_quat_wxyz": np.asarray(b.quaternion_wxyz).round(4).tolist(),
            "perceived": [round(float(c[0]), 4), round(float(c[1]), 4),
                          round(float(obb["center"]["z"] + obb["extent"]["z"]), 4), round(float(obb["extent"]["x"]), 4)],
        }
    return errs


def _pred(world, outputs):
    errs = _errors(world, outputs)
    for key, e in errs.items():
        if e is None:
            return False
        lim = 0.03 if "mug" in key else 0.025
        if np.hypot(*e["vs_aabb_mid_xy"]) > lim and np.hypot(*e["vs_pos_xy"]) > lim:
            return False
    return True


def _diag(world, outputs):
    d = {"errors": _errors(world, outputs)}
    d["bodies"] = [n for n in world.body_names() if "mug" in n or "plate" in n]
    return d


CHECKPOINTS = [
    Checkpoint(
        name="scene_objects_localized",
        subgraph="perceive_scene",
        predicate=_pred,
        rationale="each perceived mug and plate centre lies within 3 cm of its ground-truth body",
        validate=True,
        diagnostics_fn=_diag,
    ),
]
