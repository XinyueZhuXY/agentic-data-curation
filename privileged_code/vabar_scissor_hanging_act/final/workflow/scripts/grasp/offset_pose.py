"""Return a copy of a pose shifted by a random horizontal offset (and a small extra height).

Used to start the grasp approach from an off-nominal hover point, so every demo shows the
visible correction back to the true hover above the scissors before the descent.
"""
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    pose: dict[str, Any]


def run(ctx: NodeContext, pose: dict, max_xy_m: float = 0.015, min_xy_m: float = 0.006,
        max_dz_m: float = 0.02) -> Output:
    rng = np.random.default_rng()
    ang = rng.uniform(0, 2 * np.pi)
    r = rng.uniform(min_xy_m, max_xy_m)
    out = {"position": dict(pose["position"]), "rotation": dict(pose["rotation"])}
    out["position"]["x"] = float(out["position"]["x"]) + r * np.cos(ang)
    out["position"]["y"] = float(out["position"]["y"]) + r * np.sin(ang)
    out["position"]["z"] = float(out["position"]["z"]) + rng.uniform(0.0, max_dz_m)
    return {"pose": out}
