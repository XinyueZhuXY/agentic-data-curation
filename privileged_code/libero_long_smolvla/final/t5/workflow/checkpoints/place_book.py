"""Auto-generated checkpoint sidecar for subgraph `place_book`.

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


def _region_offset(world):
    """Book origin minus the back-compartment region centre, in the region's axes (briefing geometry)."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    c = world.body(CADDY)
    w, x, y, z = [float(v) for v in c.quaternion_wxyz]
    r = Rotation.from_quat([x, y, z, w]).as_matrix()
    centre = np.asarray(c.position, dtype=float) + r @ np.array([0.034, -0.0006, 0.08558])
    return np.asarray(world.body(BOOK).position, dtype=float) - centre


def book_in_back(world):
    d = _region_offset(world)
    return bool(abs(d[0]) < 0.028 and abs(d[1]) < 0.062 and -0.070 < d[2] < 0.060)


def place_diag(world):
    top, thick = _book_top(world)
    return {"book_pos": _pos(world, BOOK), "caddy_pos": _pos(world, CADDY), "book_thickness_heading_deg": thick,
            "book_minus_region_centre": [round(float(v), 4) for v in _region_offset(world)],
            "grasped": bool(world.body(BOOK).is_grasped()),
            "ee": [round(float(v), 4) for v in world.robot().ee_position]}


sg = Subgraph(name="place_book", skill="transporting-objects")
sg.add_input("compartment", type_name="Vec3")
sg.add_input("face_normal", type_name="Vec3")
sg.add_input("table_z", type_name="float")
sg.add_input("hang_m", type_name="float")
sg.add_node("compute_drop", type="script", script="scripts/place_book/plan_book_place.py",
            inputs={"compartment": Ref("in.compartment"), "face_normal": Ref("in.face_normal"),
                    "table_z": Ref("in.table_z"), "hang_m": Ref("in.hang_m"), "pad_drop_m": PAD_DROP_M,
                    "carry_bottom_m": CARRY_BOTTOM_M, "place_bottom_m": PLACE_BOTTOM_M,
                    "close_axis_offset_deg": CLOSE_AXIS_OFFSET_DEG})
sg.add_node("move_above", type="script", script="scripts/place_book/waypoint_move.py",
            inputs={"drop_x": Ref("compute_drop.drop_x"), "drop_y": Ref("compute_drop.drop_y"),
                    "drop_rotation": Ref("compute_drop.drop_rotation"), "safe_height": Ref("compute_drop.safe_height")})
sg.add_node("descend", type="tool", tool="robot.go_to_pose_cartesian",
            inputs={"pose": Ref("compute_drop.drop_pose")})
sg.add_node("settle", type="tool", tool="robot.wait_steps", inputs={"steps": 6})
sg.add_exit("placed")
for a, b in [(START, "compute_drop"), ("compute_drop", "move_above"), ("move_above", "descend"), ("descend", "settle"),
             ("settle", "placed"), ("placed", END)]:
    sg.add_edge(a, b)
sg.set_on_error("blocked")
sg.add_checkpoint("book_placed", book_in_back, diagnostics=place_diag, validate=True,
                  rationale="the book origin is inside the back-compartment region box (the native In predicate, evaluator side)")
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
