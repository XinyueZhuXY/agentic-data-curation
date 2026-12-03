"""Auto-generated checkpoint sidecar for subgraph `grasp_cheese`.

Do not edit. The original builder block is preserved verbatim
below so the harness can re-exec it and capture predicate
lambdas with their original closure cells.
"""

from __future__ import annotations

import math

import numpy as np

from gap.builder import Subgraph, Ref, START, END
from gap.runtime.verify import Checkpoint as _Checkpoint

# --- original builder block ---
SG_NAME = 'grasp_cheese'
BODY = 'cream_cheese_1'
SHORT_AXIS = True
WINDOW = 90.0
DEPTH = 0.012
OPEN_STEPS = 2
CLOSE_STEPS = 20
HOVER = 0.08
SAFE_Z = 0.3

import numpy as _np

def _xy(w, name):
    return _np.asarray(w.body(name).position, dtype=float)

def _obb_xy(o, key):
    ob = (o or {}).get(key) or {}
    c = ob.get("center") or {}
    return _np.array([c.get("x", _np.nan), c.get("y", _np.nan), c.get("z", _np.nan)], dtype=float)

sg = Subgraph(name=SG_NAME, skill="grasping-direct-ik")
sg.add_input("target_obb", type_name="OrientedBoundingBox")
sg.add_input("obstacles", type_name="str")
sg.add_input("surface_z", type_name="float")
sg.add_node("open", type="tool", tool="robot.open_gripper", inputs={"settle_steps": OPEN_STEPS})
sg.add_node("refine_grasp", type="script", script=f"scripts/{SG_NAME}/refine_top_down_grasp.py",
            inputs={"target_obb": Ref("in.target_obb"), "obstacles": Ref("in.obstacles"),
                    "surface_z": Ref("in.surface_z"), "short_axis": SHORT_AXIS, "grasp_depth_m": DEPTH,
                    "heading_window_deg": WINDOW})
sg.add_node("compute_align", type="script", script=f"scripts/{SG_NAME}/compute_align_pose.py",
            inputs={"grasp_pose": Ref("refine_grasp.grasp_pose"), "target_obb": Ref("in.target_obb"),
                    "clearance": HOVER})
sg.add_node("rotate_align", type="script", script=f"scripts/{SG_NAME}/approach_above.py",
            inputs={"align_pose": Ref("compute_align.align_pose"), "safe_z": SAFE_Z})
sg.add_node("descend", type="script", script=f"scripts/{SG_NAME}/execute_grasp_align.py",
            inputs={"pose": Ref("refine_grasp.grasp_pose")})
sg.add_node("observe", type="tool", tool="robot.get_observation")
sg.add_node("close", type="tool", tool="robot.close_gripper", inputs={"settle_steps": CLOSE_STEPS})
sg.add_exit("grasped")
for a, b in ((START, "open"), ("open", "refine_grasp"), ("refine_grasp", "compute_align"),
             ("compute_align", "rotate_align"), ("rotate_align", "descend"), ("descend", "observe"),
             ("observe", "close"), ("close", "grasped"), ("grasped", END)):
    sg.add_edge(a, b)
sg.set_on_error("failed")
sg.set_outputs(ee_pose_at_grasp=Ref("observe.arms.0.ee_pose"), grasp_pose=Ref("refine_grasp.grasp_pose"))

def _grasp_diag(w, o):
    r = w.robot(); b = w.body(BODY)
    return {"held": getattr(w.held_body(), "name", None), "gripper": float(r.gripper_open_fraction),
            "ee": _np.asarray(r.ee_position).round(4).tolist(), "obj": _np.asarray(b.position).round(4).tolist()}

sg.add_checkpoint("target_held", lambda w, o: getattr(w.held_body(), "name", "") == BODY,
                  diagnostics=_grasp_diag, validate=True, rationale="the target is between the jaws after close")
# --- end original builder block ---

CHECKPOINTS: list[_Checkpoint] = [
    _Checkpoint(
        name=_c.name,
        subgraph=sg.name,
        predicate=_c.predicate,
        diagnostics_fn=_c.diagnostics,
        rationale=_c.rationale,
        validate=_c.validate,
        weight=_c.weight,
    )
    for _c in sg._checkpoints
]
