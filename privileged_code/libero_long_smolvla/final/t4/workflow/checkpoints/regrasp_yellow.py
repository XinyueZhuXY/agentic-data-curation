"""Postcondition for regrasp_yellow: the mug is up in the hand after the lift (evaluator-side only)."""

import numpy as np
from gap.runtime.verify.checkpoints import Checkpoint

MUG = "white_yellow_mug_1"


def _pred(world):
    b = world.body(MUG)
    return bool(np.asarray(b.position)[2] > 0.06)


def _diag(world, outputs):
    b = world.body(MUG)
    d = {"mug_pos": np.asarray(b.position).round(4).tolist(), "mug_quat_wxyz": np.asarray(b.quaternion_wxyz).round(4).tolist(),
         "robot_contact": bool(b.is_grasped())}
    try:
        r = world.robot()
        d["ee"] = np.asarray(r.ee_position).round(4).tolist()
    except Exception:  # noqa: BLE001
        pass
    if outputs:
        d["tcp_above_base_m"] = outputs.get("tcp_above_base_m")
        mc = outputs.get("mug_center")
        if mc:
            d["perceived_center"] = [round(float(mc["x"]), 4), round(float(mc["y"]), 4), round(float(mc["z"]), 4)]
    return d


CHECKPOINTS = [
    Checkpoint(name="target_held", subgraph="regrasp_yellow", predicate=_pred, validate=True, diagnostics_fn=_diag,
               rationale="after the lift the mug body is clear of the table (held in the hand)"),
]
