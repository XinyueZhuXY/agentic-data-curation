"""Postcondition: the yellow-and-white mug is held by the gripper."""

import numpy as np
from gap.runtime.verify import Checkpoint


def _held(world):
    b = world.held_body()
    return b is not None and "white_yellow_mug" in b.name


def _diag(world):
    b = world.held_body()
    r = world.robot()
    out = {"held": None if b is None else b.name, "gripper": float(r.gripper_open_fraction),
           "ee": np.round(r.ee_position, 4).tolist()}
    for n in world.body_names():
        if "white_yellow_mug" in n:
            out["mug"] = np.round(world.body(n).position, 4).tolist()
            out["mug_quat"] = np.round(world.body(n).quaternion_wxyz, 4).tolist()
    return out


CHECKPOINTS = [
    Checkpoint(name="target_held", subgraph="grasp_mug", predicate=_held,
               rationale="the gripper holds the yellow-and-white mug after close", validate=True,
               diagnostics_fn=_diag)
]
