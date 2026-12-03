"""Postcondition: the camera-derived mug and microwave poses match the scene."""

import numpy as np
from gap.runtime.verify import Checkpoint


def _xyz(v):
    return np.array([v["x"], v["y"], v["z"]], dtype=float)


def _find(world, *keys):
    for n in world.body_names():
        if all(k in n for k in keys):
            return world.body(n)
    return None


def _errors(world, outputs):
    mug = _find(world, "white_yellow_mug")
    mw = _find(world, "microwave_1") or _find(world, "microwave")
    out = {"bodies": world.body_names()[:60], "articulations": world.articulation_names()}
    if mug is not None and outputs and "mug_origin" in outputs:
        out["mug_true"] = np.round(mug.position, 4).tolist()
        out["mug_err_xy_mm"] = float(np.linalg.norm((_xyz(outputs["mug_origin"]) - mug.position)[:2]) * 1000)
    if mw is not None and outputs and "mw_origin" in outputs:
        out["mw_true"] = np.round(mw.position, 4).tolist()
        out["mw_err_xy_mm"] = float(np.linalg.norm((_xyz(outputs["mw_origin"]) - mw.position)[:2]) * 1000)
    for a in world.articulation_names():
        art = world.articulation(a)
        out[f"joint:{a}"] = round(float(art.position), 4)
    return out


def _ok(world, outputs):
    e = _errors(world, outputs)
    return e.get("mug_err_xy_mm", 1e9) < 6.0 and e.get("mw_err_xy_mm", 1e9) < 6.0


CHECKPOINTS = [
    Checkpoint(
        name="scene_localized",
        subgraph="perceive_scene",
        predicate=_ok,
        rationale="mug origin and microwave origin from the camera within 6 mm of the true poses",
        validate=True,
        diagnostics_fn=_errors,
    )
]
