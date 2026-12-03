"""Auto-generated checkpoint sidecar for subgraph `grasp_book`.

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

from gap.builder import END, START, Ref, Subgraph

CLOSE_AXIS_OFFSET_DEG = 90.0
PAD_DROP_M = 0.107
GRIP_DEPTH_M = 0.025
PLACE_BOTTOM_M = 0.1
CARRY_BOTTOM_M = 0.21
COMP_OUT_M = -0.1032
COMP_RIGHT_M = -0.0026
LOOK_OFFSET_M = [-0.1, -0.1]

BOOK = "black_book_1"
CADDY = "desk_caddy_1"

# book origin -> top-face centre, in the book's own frame (briefing geometry)
_TOP = (-0.00047, -0.01215, 0.13657)


def _pos(world, name):
    return [round(float(v), 4) for v in world.body(name).position]


def _book_top(world):
    import numpy as np
    from scipy.spatial.transform import Rotation
    b = world.body(BOOK)
    w, x, y, z = [float(v) for v in b.quaternion_wxyz]
    r = Rotation.from_quat([x, y, z, w]).as_matrix()
    top = np.asarray(b.position, dtype=float) + r @ np.asarray(_TOP)
    thick = float(np.degrees(np.arctan2(r[1, 0], r[0, 0])) % 180.0)
    return [round(float(v), 4) for v in top], round(thick, 2)


def book_held(world):
    return bool(world.body(BOOK).is_grasped())


def grasp_diag(world):
    top, thick = _book_top(world)
    return {"book_top_center": top, "book_thickness_heading_deg": thick, "grasped": bool(world.body(BOOK).is_grasped()),
            "ee": [round(float(v), 4) for v in world.robot().ee_position]}


sg = Subgraph(name="grasp_book", skill="grasping-direct-ik")
sg.add_input("book_obb", type_name="OrientedBoundingBox")
sg.add_node("plan_look", type="script", script="scripts/grasp_book/plan_survey_view.py",
            inputs={"target_obb": Ref("in.book_obb"), "offset_m": LOOK_OFFSET_M})
sg.add_node("open", type="tool", tool="robot.open_gripper", inputs={"settle_steps": 5})
sg.add_node("look", type="tool", tool="robot.go_to_pose", inputs={"pose": Ref("plan_look.look_pose")})
sg.add_node("settle", type="tool", tool="robot.wait_steps", inputs={"steps": 4})
sg.add_node("observe_close", type="tool", tool="robot.get_observation")
sg.add_node("perceive_close", type="script", script="scripts/grasp_book/perceive_by_height.py",
            inputs={"frame": Ref("observe_close.cameras.1"),
                    "min_height_m": 0.112, "max_height_m": 0.16, "max_footprint_m": 0.16, "select": "largest"})
sg.add_node("refine_grasp", type="script", script="scripts/grasp_book/plan_book_grasp.py",
            inputs={"target_obb": Ref("perceive_close.obb"), "grip_depth_m": GRIP_DEPTH_M, "pad_drop_m": PAD_DROP_M,
                    "reference": Ref("plan_look.coarse_center"), "close_axis_offset_deg": CLOSE_AXIS_OFFSET_DEG})
sg.add_node("compute_align", type="script", script="scripts/grasp_book/compute_align_pose.py",
            inputs={"grasp_pose": Ref("refine_grasp.grasp_pose"), "target_obb": Ref("perceive_close.obb"),
                    "clearance": 0.07})
sg.add_node("rotate_align", type="script", script="scripts/grasp_book/execute_grasp_align.py",
            inputs={"pose": Ref("compute_align.align_pose")})
sg.add_node("descend", type="tool", tool="robot.go_to_pose_cartesian", inputs={"pose": Ref("refine_grasp.grasp_pose")})
sg.add_node("close", type="tool", tool="robot.close_gripper", inputs={"settle_steps": 25})
sg.add_node("observe_grip", type="tool", tool="robot.get_observation")
sg.add_node("verify", type="script", script="scripts/grasp_book/verify_grip.py", inputs={"arms": Ref("observe_grip.arms")})
sg.add_exit("grasped")
sg.add_exit("missed")
sg.add_exit("lost")
for a, b in [(START, "plan_look"), ("plan_look", "open"), ("open", "look"), ("look", "settle"),
             ("settle", "observe_close"), ("observe_close", "perceive_close"),
             ("compute_align", "rotate_align"), ("rotate_align", "descend"),
             ("descend", "close"), ("close", "observe_grip"), ("observe_grip", "verify")]:
    sg.add_edge(a, b)
sg.add_conditional_edges("perceive_close", {"found": "refine_grasp", "not_found": "lost"}, router_field="route")
sg.add_conditional_edges("refine_grasp", {"found": "compute_align", "disagree": "lost"}, router_field="route")
sg.add_conditional_edges("verify", {"held": "grasped", "missed": "missed"}, router_field="route")
for e in ("grasped", "missed", "lost"):
    sg.add_edge(e, END)
sg.set_outputs(hang_m=Ref("refine_grasp.hang_m"), grasp_pose=Ref("refine_grasp.grasp_pose"))
sg.set_on_error("failed")
sg.add_checkpoint("book_held", book_held, diagnostics=grasp_diag, validate=True,
                  rationale="the jaws are on the book after the close")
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
